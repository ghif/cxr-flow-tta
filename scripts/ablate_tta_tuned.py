#!/usr/bin/env python3
"""Ablate lower LR + TorchTPU-safe op_threshs calibration for CoWA, TENT, and EATA."""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torchxrayvision as xrv


REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flow_tta.paths import OUTPUT_ROOT  # noqa: E402

from evaluate_cowa_cross_domain import (  # noqa: E402
    CoWATorchTPU,
    DEFAULT_WEIGHTS_CACHE,
    WEIGHTS,
    compute_metrics,
    install_tpu_batchnorm_stats_fix,
    load_target_tensors,
    seed_everything,
)
from evaluate_tta_baselines_cross_domain import (  # noqa: E402
    _binary_entropy,
    _evaluate_logits,
    _select_bn_params,
)


PAIRS = [
    ("chexpert", "nih"),
    ("padchest", "nih"),
    ("chexpert", "padchest"),
    ("padchest", "chexpert"),
]


def safe_op_norm(probs: torch.Tensor, thresh: torch.Tensor) -> torch.Tensor:
    """TorchTPU-safe elementwise equivalent of xrv.models.op_norm (no aten.index_put)."""
    t = thresh.unsqueeze(0).expand_as(probs)
    safe_t = torch.where(torch.isnan(t), torch.full_like(t, 0.5), t)
    low = probs / (safe_t * 2.0)
    high = 1.0 - ((1.0 - probs) / ((1.0 - safe_t) * 2.0))
    scaled = torch.where(probs < safe_t, low, high)
    return torch.where(torch.isnan(t), probs, scaled)


def forward_calibrated(
    model: nn.Module,
    x: torch.Tensor,
    class_indices: list[int],
    thresh: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    if device.type == "tpu":
        with torch.autocast("tpu", dtype=torch.bfloat16):
            logits = model(x)[:, class_indices]
    else:
        logits = model(x)[:, class_indices]
    probs = torch.sigmoid(logits.float())
    if thresh is not None:
        probs = safe_op_norm(probs, thresh)
    return probs


def run_cowa_cfg(
    model: nn.Module,
    loader: DataLoader,
    class_indices: list[int],
    thresh: torch.Tensor | None,
    device: torch.device,
    lr: float,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    adapter = CoWATorchTPU(model, class_indices, device, lr=lr, min_weight=0.01, seed=seed)
    if thresh is not None:
        adapter._forward_probs = lambda x: forward_calibrated(model, x, class_indices, thresh, device)  # type: ignore[method-assign]
    y, scores, _ = adapter.adapt_and_evaluate(loader)
    return y, scores


def run_tent_cfg(
    model: nn.Module,
    loader: DataLoader,
    class_indices: list[int],
    thresh: torch.Tensor | None,
    device: torch.device,
    lr: float,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    seed_everything(seed)
    params = _select_bn_params(model)
    optimizer = torch.optim.Adam(params, lr=lr)
    model.train()
    for x, _ in loader:
        x = x.to(device)
        probs = forward_calibrated(model, x, class_indices, thresh, device)
        loss = _binary_entropy(probs).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return _evaluate_logits(model, loader, class_indices, device)


def run_eata_cfg(
    model: nn.Module,
    loader: DataLoader,
    class_indices: list[int],
    thresh: torch.Tensor | None,
    device: torch.device,
    lr: float,
    fisher_alpha: float = 500.0,
    e_margin: float = 0.4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    seed_everything(seed)
    params = _select_bn_params(model)
    optimizer = torch.optim.Adam(params, lr=lr)
    anchor = {
        n: p.clone().detach()
        for n, p in model.named_parameters()
        if "bn" in n.lower() or "norm" in n.lower()
    }
    fishers = {
        n: torch.full_like(p, 1e-4, device=device)
        for n, p in model.named_parameters()
        if "bn" in n.lower() or "norm" in n.lower()
    }
    log2 = math.log(2.0)

    model.train()
    n_batches = 0
    for x, _ in loader:
        x = x.to(device)
        probs = forward_calibrated(model, x, class_indices, thresh, device)
        ent = _binary_entropy(probs).mean()
        optimizer.zero_grad()
        ent.backward()
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in fishers and p.grad is not None:
                    fishers[n] += p.grad.pow(2)
        optimizer.zero_grad()
        n_batches += 1
    if n_batches > 0:
        for n in fishers:
            fishers[n] /= n_batches

    for x, _ in loader:
        x = x.to(device)
        model.train()
        probs = forward_calibrated(model, x, class_indices, thresh, device)
        ent = _binary_entropy(probs).mean(dim=1) / log2
        mask = ent < e_margin
        if int(mask.sum().item()) == 0:
            continue
        ent_loss = ent[mask].mean()
        fisher_loss = torch.zeros((), device=device)
        for n, p in model.named_parameters():
            if n in fishers:
                fisher_loss = fisher_loss + (fishers[n] * (p - anchor[n]).pow(2)).sum()
        loss = ent_loss + fisher_alpha * fisher_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return _evaluate_logits(model, loader, class_indices, device)


def main() -> None:
    import torch_tpu  # noqa: F401

    device = torch.device("tpu")
    torch.set_num_threads(32)
    out_root = OUTPUT_ROOT / "tta_tuned_ablation"
    out_root.mkdir(parents=True, exist_ok=True)

    configs = [
        ("cowa_lr1e-4_uncal", "cowa", 1e-4, False),
        ("cowa_lr1e-4_opnorm", "cowa", 1e-4, True),
        ("cowa_lr5e-5_opnorm", "cowa", 5e-5, True),
        ("tent_lr1e-4_uncal", "tent", 1e-4, False),
        ("tent_lr1e-4_opnorm", "tent", 1e-4, True),
        ("tent_lr5e-5_opnorm", "tent", 5e-5, True),
        ("eata_lr1e-4_fa500_opnorm", "eata", 1e-4, True),
    ]

    by_target: dict[str, list[str]] = {}
    for src, tgt in PAIRS:
        by_target.setdefault(tgt, []).append(src)

    rows = []
    for tgt, srcs in by_target.items():
        images, labels, tasks = load_target_tensors(tgt)
        ds = TensorDataset(images, labels)
        loader = DataLoader(ds, batch_size=64, shuffle=False)

        for src in srcs:
            base_cpu = xrv.models.DenseNet(weights=WEIGHTS[src], cache_dir=str(DEFAULT_WEIGHTS_CACHE))
            raw_thresh = base_cpu.op_threshs.detach().clone() if base_cpu.op_threshs is not None else None
            base_cpu.op_threshs = None
            base_cpu.apply_sigmoid = False
            pathologies = list(base_cpu.pathologies)
            class_indices = [pathologies.index(head) for _, head in tasks]
            install_tpu_batchnorm_stats_fix(base_cpu)

            thresh_dev = raw_thresh[class_indices].to(device) if raw_thresh is not None else None

            # Baseline
            m0 = copy.deepcopy(base_cpu).to(device)
            yb, sb = _evaluate_logits(m0, loader, class_indices, device)
            no_adapt_auc = compute_metrics(yb, sb, tasks)["_macro"]["macro_auroc"]
            del m0

            for cfg_name, algo, lr, use_opnorm in configs:
                m = copy.deepcopy(base_cpu).to(device)
                th = thresh_dev if use_opnorm else None
                t0 = time.perf_counter()
                if algo == "cowa":
                    y, s = run_cowa_cfg(m, loader, class_indices, th, device, lr=lr)
                elif algo == "tent":
                    y, s = run_tent_cfg(m, loader, class_indices, th, device, lr=lr)
                else:
                    y, s = run_eata_cfg(m, loader, class_indices, th, device, lr=lr, fisher_alpha=500.0)
                dt = time.perf_counter() - t0
                auc = compute_metrics(y, s, tasks)["_macro"]["macro_auroc"]
                rows.append(
                    {
                        "pair": f"{src}_to_{tgt}",
                        "config": cfg_name,
                        "no_adapt": round(no_adapt_auc, 4),
                        "auroc": round(auc, 4),
                        "delta": round(auc - no_adapt_auc, 4),
                        "seconds": round(dt, 2),
                    }
                )
                print(json.dumps(rows[-1]), flush=True)
                del m
            del base_cpu
        del images, labels, ds, loader

    pd.DataFrame(rows).to_csv(out_root / "ablation.csv", index=False)
    print(json.dumps({"status": "done"}), flush=True)


if __name__ == "__main__":
    main()
