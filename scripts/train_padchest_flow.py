#!/usr/bin/env python3
"""Train Path B FiLM-conditional 224x224 Rectified Flow on PadChest frontal train split."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from flow_tta.data.padchest import PadChestFlowDataset  # noqa: E402
from flow_tta.flow.rectified_flow import flow_matching_loss  # noqa: E402
from flow_tta.models.unet import UNet2D  # noqa: E402
from flow_tta.paths import OUTPUT_ROOT  # noqa: E402


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """Update EMA parameters in-place."""
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def run_step(
    model: nn.Module,
    x1: torch.Tensor,
    cond: torch.Tensor | None,
    cond_drop_prob: float,
) -> torch.Tensor:
    return flow_matching_loss(model, x1, cond=cond, cond_drop_prob=cond_drop_prob)


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    model_dtype: torch.dtype,
    max_batches: int | None = None,
) -> float:
    model.eval()
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    count = 0
    for idx, batch in enumerate(val_loader):
        if max_batches is not None and idx >= max_batches:
            break
        if isinstance(batch, (tuple, list)):
            x1, cond = batch[0].to(device, dtype=model_dtype), batch[1].to(device)
        else:
            x1, cond = batch.to(device, dtype=model_dtype), None
        loss = run_step(model, x1, cond, cond_drop_prob=0.0)
        total_loss = total_loss + loss.float()
        count += 1
    model.train()
    return float(total_loss.item()) / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "padchest_rectified_flow_path_b")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--cond-drop-prob", type=float, default=0.15)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--unconditional", action="store_true")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="tpu")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=50)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "tpu":
        import torch_tpu  # noqa: F401

    args.output_dir.mkdir(parents=True, exist_ok=True)
    return_cond = not args.unconditional

    train_ds = PadChestFlowDataset(split="train", return_cond=return_cond)
    val_ds = PadChestFlowDataset(
        split="valid",
        return_cond=return_cond,
        manufacturer_vocab=train_ds.manufacturer_vocab,
    )
    cond_dims = train_ds.cond_dims if return_cond else None

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=max(1, args.num_workers // 2),
        persistent_workers=args.num_workers > 0,
    )

    model_dtype = torch.bfloat16 if device.type == "tpu" else torch.float32
    raw_model = UNet2D(
        in_channels=1,
        base_channels=args.base_channels,
        channel_mults=(1, 2, 4, 4),
        attn_resolutions=(28, 14),
        cond_dims=cond_dims,
        input_size=224,
    )
    ema_model = copy.deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    start_epoch = 1
    best_val = float("inf")
    history: list[dict[str, float | int]] = []
    global_step = 0
    resume_opt_state = None

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        resume_opt_state = ckpt.get("optimizer")
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_val = float(ckpt.get("val_loss", float("inf")))
        hist_path = args.output_dir / "history.json"
        if hist_path.is_file():
            history = json.loads(hist_path.read_text(encoding="utf-8"))

    raw_model = raw_model.to(device, dtype=model_dtype)
    ema_model = ema_model.to(device, dtype=model_dtype)

    model: nn.Module = raw_model
    if device.type == "tpu" and not args.no_compile:
        print(json.dumps({"status": "compiling UNet2D", "backend": "tpu", "dynamic": False}), flush=True)
        model = torch.compile(raw_model, backend="tpu", dynamic=False)

    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if resume_opt_state is not None:
        optimizer.load_state_dict(resume_opt_state)
    steps_per_epoch = args.max_steps_per_epoch or len(train_loader)
    opt_steps_per_epoch = max(1, math.ceil(steps_per_epoch / args.grad_accum_steps))
    total_steps = max(1, args.epochs * opt_steps_per_epoch)
    warmup_steps = min(500, max(1, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    last_opt_step = (start_epoch - 1) * opt_steps_per_epoch - 1
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch=last_opt_step)

    config = {
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "steps_per_epoch": steps_per_epoch,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "lr": args.lr,
        "base_channels": args.base_channels,
        "cond_drop_prob": args.cond_drop_prob,
        "ema_decay": args.ema_decay,
        "unconditional": args.unconditional,
        "cond_dims": cond_dims,
        "projection_vocab": train_ds.projection_vocab,
        "modality_vocab": train_ds.modality_vocab,
        "manufacturer_vocab": train_ds.manufacturer_vocab,
        "num_params": sum(p.numel() for p in raw_model.parameters()),
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"config": config, "start_epoch": start_epoch}), flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t_ep = time.time()
        running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        ep_steps = 0

        for step, batch in enumerate(train_loader, start=1):
            if args.max_steps_per_epoch is not None and step > args.max_steps_per_epoch:
                break
            if isinstance(batch, (tuple, list)):
                x1, cond = batch[0].to(device, dtype=model_dtype), batch[1].to(device)
            else:
                x1, cond = batch.to(device, dtype=model_dtype), None

            if (step - 1) % args.grad_accum_steps == 0:
                optimizer.zero_grad(set_to_none=True)
            loss = run_step(model, x1, cond, cond_drop_prob=args.cond_drop_prob)
            (loss / args.grad_accum_steps).backward()

            if step % args.grad_accum_steps == 0 or step == steps_per_epoch:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                update_ema(ema_model, raw_model, args.ema_decay)

            running_loss_t = running_loss_t + loss.detach().float()
            ep_steps += 1
            global_step += 1

            if step % args.log_every == 0 or step == steps_per_epoch:
                avg_loss = float(running_loss_t.item()) / ep_steps
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "step": step,
                            "global_step": global_step,
                            "train_loss": round(avg_loss, 6),
                            "lr": round(scheduler.get_last_lr()[0], 8),
                            "elapsed_s": round(time.time() - t_ep, 2),
                        }
                    ),
                    flush=True,
                )

        train_loss = float(running_loss_t.item()) / max(ep_steps, 1)
        val_loss = evaluate_val(ema_model, val_loader, device, model_dtype, max_batches=args.max_val_batches)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "epoch_time_s": round(time.time() - t_ep, 2),
        }
        history.append(record)
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(record), flush=True)

        ckpt = {
            "epoch": epoch,
            "global_step": global_step,
            "model": raw_model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_loss": val_loss,
            "cond_dims": cond_dims,
            "base_channels": args.base_channels,
            "manufacturer_vocab": train_ds.manufacturer_vocab,
        }
        torch.save(ckpt, args.output_dir / "last.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, args.output_dir / "best.pt")
        if epoch % args.save_every == 0:
            torch.save(ckpt, args.output_dir / f"epoch_{epoch:03d}.pt")


if __name__ == "__main__":
    main()
