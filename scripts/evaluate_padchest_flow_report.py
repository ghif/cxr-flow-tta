#!/usr/bin/env python3
"""Evaluate trained PadChest Path B Rectified Flow and generate figures + metrics for the report."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchxrayvision as xrv

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evaluate_cowa_cross_domain import DEFAULT_WEIGHTS_CACHE, TASKS_5, TASKS_6, load_target_tensors  # noqa: E402
from flow_tta.data.padchest import PadChestFlowDataset  # noqa: E402
from flow_tta.flow.rectified_flow import counterfactual_edit, flow_matching_loss, sdedit_project  # noqa: E402
from flow_tta.models.unet import UNet2D  # noqa: E402
from flow_tta.paths import DATA_ROOT, OUTPUT_ROOT  # noqa: E402

RUN_DIR = OUTPUT_ROOT / "padchest_rectified_flow_path_b"
ASSETS_DIR = REPO / "docs/assets/padchest_rf"


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact binary AUROC via rank-sum (Mann-Whitney U) without sklearn."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    pos_ranks = ranks[y_true == 1].sum()
    return float((pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_ssim_batch(x: torch.Tensor, y: torch.Tensor) -> float:
    """Compute mean SSIM over (B, 1, H, W) tensors in [0, 1]."""
    c1, c2 = 0.01**2, 0.03**2
    mu_x = F.avg_pool2d(x, 11, stride=1, padding=5)
    mu_y = F.avg_pool2d(y, 11, stride=1, padding=5)
    sigma_x = F.avg_pool2d(x * x, 11, stride=1, padding=5) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, 11, stride=1, padding=5) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, 11, stride=1, padding=5) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return float((num / (den + 1e-8)).mean().item())


def compute_psnr_batch(x: torch.Tensor, y: torch.Tensor) -> float:
    """Compute mean PSNR (dB) over (B, 1, H, W) tensors in [0, 1]."""
    mse = F.mse_loss(x, y, reduction="none").mean(dim=(1, 2, 3)).clamp(min=1e-10)
    return float((10.0 * torch.log10(1.0 / mse)).mean().item())


def frechet_distance(feats_a: np.ndarray, feats_b: np.ndarray) -> float:
    """Compute Frechet distance between two (N, D) feature arrays."""
    mu_a, mu_b = feats_a.mean(axis=0), feats_b.mean(axis=0)
    cov_a = np.cov(feats_a, rowvar=False) + np.eye(feats_a.shape[1]) * 1e-5
    cov_b = np.cov(feats_b, rowvar=False) + np.eye(feats_b.shape[1]) * 1e-5
    diff = mu_a - mu_b
    # Symmetric matrix square root via eigendecomposition
    prod = cov_a @ cov_b
    eigvals = np.linalg.eigvals(prod).real
    eigvals = np.clip(eigvals, 0.0, None)
    tr_sqrt = float(np.sum(np.sqrt(eigvals)))
    return float(diff @ diff + np.trace(cov_a) + np.trace(cov_b) - 2.0 * tr_sqrt)


class XrvFeatureAndLogits(nn.Module):
    """Compiled-friendly wrapper returning pooled features and classifier logits."""

    def __init__(self, xrv_model: nn.Module) -> None:
        super().__init__()
        self.features = xrv_model.features
        self.classifier = xrv_model.classifier

    def forward(self, xb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fmap = self.features(xb)
        pooled = F.adaptive_avg_pool2d(F.relu(fmap), (1, 1)).flatten(1)
        return pooled, self.classifier(pooled)


@torch.no_grad()
def extract_xrv_features_and_logits(
    xrv_wrapper: nn.Module,
    imgs_m1_1: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract pooled DenseNet-121 penultimate features and logits from [-1, 1] images."""
    feats_list, logits_list = [], []
    n = imgs_m1_1.shape[0]
    for i in range(0, n, batch_size):
        chunk = imgs_m1_1[i : i + batch_size]
        cur = chunk.shape[0]
        if cur < batch_size:
            pad = torch.zeros((batch_size - cur, *chunk.shape[1:]), dtype=chunk.dtype)
            chunk = torch.cat((chunk, pad), dim=0)
        xb = (chunk * 1024.0).to(device, dtype=torch.bfloat16 if device.type == "tpu" else torch.float32)
        pooled, logits = xrv_wrapper(xb)
        feats_list.append(pooled[:cur].float().cpu().numpy())
        logits_list.append(logits[:cur].float().cpu().numpy())
    return np.concatenate(feats_list, axis=0), np.concatenate(logits_list, axis=0)


@torch.no_grad()
def sdedit_batched(
    model: nn.Module,
    imgs_m1_1: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    t0: float,
    steps: int,
    high_pass_beta: float = 0.0,
    batch_size: int = 64,
) -> torch.Tensor:
    """Run fixed-batch SDEdit projection (padding final batch for torch.compile)."""
    out_chunks = []
    n = imgs_m1_1.shape[0]
    for i in range(0, n, batch_size):
        chunk = imgs_m1_1[i : i + batch_size]
        cur = chunk.shape[0]
        if cur < batch_size:
            pad = torch.zeros((batch_size - cur, *chunk.shape[1:]), dtype=chunk.dtype)
            chunk = torch.cat((chunk, pad), dim=0)
        xb = chunk.to(device, dtype=dtype)
        torch.manual_seed(42 + i)
        proj = sdedit_project(model, xb, t0=t0, steps=steps, cond=None, high_pass_beta=high_pass_beta)
        out_chunks.append(proj[:cur].float().cpu())
    return torch.cat(out_chunks, dim=0)


@torch.no_grad()
def generate_samples(
    model: nn.Module,
    n: int,
    steps: int,
    cond: torch.Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 123,
    cfg_scale: float = 1.5,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_t = torch.randn((n, 1, 224, 224), generator=gen).to(device, dtype=dtype)
    dt = 1.0 / steps
    for k in range(steps):
        t = torch.full((n,), k * dt, device=device, dtype=dtype)
        if cond is None or cfg_scale == 1.0:
            v = model(x_t, t, cond)
        else:
            v_u = model(x_t, t, None)
            v_c = model(x_t, t, cond)
            v = v_u + cfg_scale * (v_c - v_u)
        x_t = x_t + dt * v
    return x_t.clamp(-1.0, 1.0).float().cpu()


def load_unet_from_ckpt(ckpt_path: Path, key: str, config: dict, device: torch.device, dtype: torch.dtype) -> UNet2D:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = UNet2D(
        in_channels=1,
        base_channels=config["base_channels"],
        channel_mults=(1, 2, 4, 4),
        attn_resolutions=(28, 14),
        cond_dims=config["cond_dims"],
        input_size=224,
    )
    model.load_state_dict(ckpt[key])
    return model.to(device, dtype=dtype).eval()


def plot_loss_curves(history: list[dict], out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    train_l = [h["train_loss"] for h in history]
    val_l = [h["val_loss"] for h in history]
    times = [h["epoch_time_s"] / 60.0 for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(epochs, train_l, "o-", label="Train Loss (raw model)", linewidth=2)
    ax1.plot(epochs, val_l, "s--", label="Val Loss (EMA model)", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Flow-Matching MSE")
    ax1.set_title("PadChest Path B Training & EMA Validation Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    colors = ["#ef4444" if t > 60 else "#2563eb" for t in times]
    ax2.bar(epochs, times, color=colors)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Wall-Clock Time (min)")
    ax2.set_title("Per-Epoch Runtime (Eager Ep 1 vs. Compiled Ep 2–10)")
    ax2.grid(True, axis="y", alpha=0.3)
    for e, t in zip(epochs, times):
        ax2.text(e, t + 2, f"{t:.1f}m", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_uncond_samples(samples_by_row: list[tuple[str, torch.Tensor]], out_path: Path) -> None:
    nrows = len(samples_by_row)
    ncols = samples_by_row[0][1].shape[0]
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.2, nrows * 2.3))
    for r, (label, imgs) in enumerate(samples_by_row):
        for c in range(ncols):
            ax = axes[r, c]
            ax.imshow(imgs[c, 0].numpy(), cmap="gray", vmin=-1.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(label, fontsize=10, fontweight="bold")
    fig.suptitle("De Novo PadChest Generations (Path B Rectified Flow, epoch_010 raw)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_sdedit_grid(
    raw_nih: torch.Tensor,
    proj_dict: dict[float, torch.Tensor],
    out_path: Path,
) -> None:
    n = raw_nih.shape[0]
    t0s = sorted(proj_dict.keys())
    ncols = 1 + len(t0s) * 2
    fig, axes = plt.subplots(n, ncols, figsize=(ncols * 2.0, n * 2.1))
    for r in range(n):
        axes[r, 0].imshow(raw_nih[r, 0].numpy(), cmap="gray", vmin=-1, vmax=1)
        axes[r, 0].set_xticks([])
        axes[r, 0].set_yticks([])
        if r == 0:
            axes[r, 0].set_title("Raw NIH (x_T)", fontsize=9, fontweight="bold")
        for idx, t0 in enumerate(t0s):
            col_p = 1 + idx * 2
            col_d = col_p + 1
            proj = proj_dict[t0]
            diff = (proj[r, 0] - raw_nih[r, 0]).abs().numpy()
            axes[r, col_p].imshow(proj[r, 0].numpy(), cmap="gray", vmin=-1, vmax=1)
            axes[r, col_p].set_xticks([])
            axes[r, col_p].set_yticks([])
            axes[r, col_d].imshow(diff, cmap="magma", vmin=0.0, vmax=0.4)
            axes[r, col_d].set_xticks([])
            axes[r, col_d].set_yticks([])
            if r == 0:
                axes[r, col_p].set_title(f"SDEdit t0={t0}", fontsize=9, fontweight="bold")
                axes[r, col_d].set_title(f"|Δx| t0={t0}", fontsize=9, fontweight="bold")
    fig.suptitle("Cross-Domain NIH → PadChest 3-Step SDEdit Projection", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_counterfactuals(
    orig: torch.Tensor,
    cf_view: torch.Tensor,
    cf_mod: torch.Tensor,
    labels: list[str],
    out_path: Path,
) -> None:
    n = orig.shape[0]
    fig, axes = plt.subplots(n, 5, figsize=(11.0, n * 2.2))
    titles = ["Original CXR", "do(Projection=PA)", "|Δ View|", "do(Modality=DX)", "|Δ Modality|"]
    for r in range(n):
        imgs = [
            (orig[r, 0].numpy(), "gray", -1, 1),
            (cf_view[r, 0].numpy(), "gray", -1, 1),
            ((cf_view[r, 0] - orig[r, 0]).abs().numpy(), "magma", 0, 0.35),
            (cf_mod[r, 0].numpy(), "gray", -1, 1),
            ((cf_mod[r, 0] - orig[r, 0]).abs().numpy(), "magma", 0, 0.35),
        ]
        for c, (arr, cmap, vmin, vmax) in enumerate(imgs):
            axes[r, c].imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=9, fontweight="bold")
        axes[r, 0].set_ylabel(labels[r], fontsize=8)
    fig.suptitle("Path B Counterfactual Acquisition Edits (8-Step ODE Inversion)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_xraydar_audit(
    raw_x: torch.Tensor,
    proj_x: torch.Tensor,
    bboxes_list: list[list[tuple[float, float, float, float]]],
    ratios: list[float],
    out_path: Path,
) -> None:
    n = raw_x.shape[0]
    fig, axes = plt.subplots(n, 3, figsize=(7.5, n * 2.4))
    titles = ["Raw X-Raydar + BBox", "SDEdit (t0=0.75, K=3)", "|Δx| Heatmap"]
    for r in range(n):
        axes[r, 0].imshow(raw_x[r, 0].numpy(), cmap="gray", vmin=-1, vmax=1)
        axes[r, 1].imshow(proj_x[r, 0].numpy(), cmap="gray", vmin=-1, vmax=1)
        diff = (proj_x[r, 0] - raw_x[r, 0]).abs().numpy()
        axes[r, 2].imshow(diff, cmap="magma", vmin=0.0, vmax=0.35)
        for c in range(3):
            for x1, y1, x2, y2 in bboxes_list[r]:
                rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.4, edgecolor="#22c55e", facecolor="none")
                axes[r, c].add_patch(rect)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=9, fontweight="bold")
        axes[r, 0].set_ylabel(f"Ratio: {ratios[r]:.2f}x", fontsize=9, fontweight="bold")
    fig.suptitle("X-Raydar Spatial Preservation Audit (Outside / Inside BBox Edit Ratio)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("tpu")
    import torch_tpu  # noqa: F401
    dtype = torch.bfloat16

    config = json.loads((RUN_DIR / "config.json").read_text())
    history = json.loads((RUN_DIR / "history.json").read_text())
    plot_loss_curves(history, ASSETS_DIR / "loss_curves.png")

    raw10 = load_unet_from_ckpt(RUN_DIR / "epoch_010.pt", "model", config, device, dtype)
    ema03 = load_unet_from_ckpt(RUN_DIR / "best.pt", "ema_model", config, device, dtype)

    # 1. PadChest valid subset (N=256)
    val_ds = PadChestFlowDataset(
        split="valid",
        return_cond=True,
        manufacturer_vocab=config["manufacturer_vocab"],
        max_samples=256,
    )
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, drop_last=True)
    val_imgs = torch.cat([b[0] for b in val_loader], dim=0)
    val_conds = torch.cat([b[1] for b in val_loader], dim=0)

    # Compare raw flow-matching val loss on epoch_010 model vs best.pt ema_model
    with torch.no_grad():
        torch.manual_seed(42)
        l_raw10 = float(flow_matching_loss(raw10, val_imgs[:64].to(device, dtype=dtype), val_conds[:64].to(device), cond_drop_prob=0.0).float().item())
        torch.manual_seed(42)
        l_ema03 = float(flow_matching_loss(ema03, val_imgs[:64].to(device, dtype=dtype), val_conds[:64].to(device), cond_drop_prob=0.0).float().item())

    # 2. Load frozen DenseNet-121 PadChest classifier for FID + AUROC (compiled for TPU)
    xrv_base = xrv.models.DenseNet(weights="densenet121-res224-pc", cache_dir=str(DEFAULT_WEIGHTS_CACHE)).to(device, dtype=dtype).eval()
    xrv_pathologies = list(xrv_base.pathologies)
    xrv_model = torch.compile(XrvFeatureAndLogits(xrv_base).eval(), backend="tpu", dynamic=False)
    raw10_c = torch.compile(raw10, backend="tpu", dynamic=False)
    pc_feats_real, _ = extract_xrv_features_and_logits(xrv_model, val_imgs, device)

    # 3. Step-count ablation on PadChest valid (t0=0.75) + de novo FID
    step_ablation: list[dict] = []
    for name, mdl in [("epoch_010_raw", raw10), ("best_ep03_ema", ema03)]:
        for steps in (2, 4, 8, 25):
            gen_imgs = generate_samples(mdl, n=128, steps=steps, cond=None, device=device, dtype=dtype, seed=42)
            gen_feats, _ = extract_xrv_features_and_logits(xrv_model, gen_imgs, device)
            fd_gen = frechet_distance(pc_feats_real, gen_feats)

            # SDEdit reconstruction at t0=0.75
            rec_list = []
            for i in range(0, val_imgs.shape[0], 32):
                xb = val_imgs[i : i + 32].to(device, dtype=dtype)
                with torch.no_grad():
                    torch.manual_seed(42 + i)
                    rec = sdedit_project(mdl, xb, t0=0.75, steps=steps, cond=None)
                rec_list.append(rec.float().cpu())
            rec_all = torch.cat(rec_list, dim=0)
            x01 = (val_imgs + 1.0) * 0.5
            r01 = (rec_all + 1.0) * 0.5
            step_ablation.append(
                {
                    "checkpoint": name,
                    "steps": steps,
                    "psnr_db": round(compute_psnr_batch(x01, r01), 3),
                    "ssim": round(compute_ssim_batch(x01, r01), 4),
                    "l1": round(float(F.l1_loss(x01, r01).item()), 4),
                    "frechet_dist_denovo": round(fd_gen, 3),
                }
            )

    # 4. De novo visual figure (K=2, 4, 8, 25 unconditional + conditional PA/AP)
    vis_rows = []
    for steps in (2, 4, 8, 25):
        vis_rows.append((f"Uncond K={steps}", generate_samples(raw10, 4, steps, None, device, dtype, seed=77)))
    pa_cond = torch.tensor([[1, 2, 1]] * 4, dtype=torch.long, device=device)
    ap_cond = torch.tensor([[2, 1, 1]] * 4, dtype=torch.long, device=device)
    vis_rows.append(("PA+DX K=8", generate_samples(raw10, 4, 8, pa_cond, device, dtype, seed=77, cfg_scale=1.5)))
    vis_rows.append(("AP+CR K=8", generate_samples(raw10, 4, 8, ap_cond, device, dtype, seed=77, cfg_scale=1.5)))
    plot_uncond_samples(vis_rows, ASSETS_DIR / "uncond_samples_steps.png")

    # 5. Counterfactual visual figure on 4 AP/CR PadChest samples
    ap_indices = [i for i, (p, m) in enumerate(zip(val_ds.projections, val_ds.modalities)) if p == "AP" and m == "CR"][:4]
    if len(ap_indices) < 4:
        ap_indices = list(range(4))
    orig_cf = torch.stack([val_ds[i][0] for i in ap_indices], dim=0).to(device, dtype=dtype)
    c_src = torch.stack([val_ds[i][1] for i in ap_indices], dim=0).to(device)
    c_view = c_src.clone()
    c_view[:, 0] = 1  # PA
    c_mod = c_src.clone()
    c_mod[:, 1] = 2  # DX
    cf_v = counterfactual_edit(raw10, orig_cf, c_src, c_view, t_inv=0.75, steps=8, cfg_scale=1.5).float().cpu()
    cf_m = counterfactual_edit(raw10, orig_cf, c_src, c_mod, t_inv=0.75, steps=8, cfg_scale=1.5).float().cpu()
    cf_labels = [f"{val_ds.projections[i]}/{val_ds.modalities[i]}" for i in ap_indices]
    plot_counterfactuals(orig_cf.float().cpu(), cf_v, cf_m, cf_labels, ASSETS_DIR / "counterfactual_pa_ap_cr_dx.png")

    # 6. Full PadChest -> NIH benchmark (N=25,596) with cached tensor + compiled TPU inference
    nih_cache = REPO / "cache/nih_test_224.pt"
    if nih_cache.is_file():
        cached = torch.load(nih_cache, map_location="cpu", weights_only=False)
        nih_x_1024, nih_y, tasks6 = cached["x"], cached["y"], cached["tasks"]
    else:
        nih_x_1024, nih_y, tasks6 = load_target_tensors("nih", num_workers=8)
        nih_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"x": nih_x_1024, "y": nih_y, "tasks": tasks6}, nih_cache)
    nih_x_m1_1 = nih_x_1024 / 1024.0
    nih_idx = [xrv_pathologies.index(p) for _, p in tasks6]

    t_start = time.time()
    nih_feats_raw, nih_logits_raw = extract_xrv_features_and_logits(xrv_model, nih_x_m1_1, device)
    no_adapt_aucs = [
        float(roc_auc_score(nih_y[:, i].numpy(), nih_logits_raw[:, idx]))
        for i, idx in enumerate(nih_idx)
    ]
    fd_nih_raw = frechet_distance(pc_feats_real, nih_feats_raw[:512])
    nih_results: list[dict] = [
        {
            "method": "No Adapt.",
            "t0": None,
            "steps": 0,
            "high_pass_beta": 0.0,
            "macro_auroc": round(float(np.mean(no_adapt_aucs)), 4),
            "per_task_auroc": {name: round(auc, 4) for (name, _), auc in zip(tasks6, no_adapt_aucs)},
            "frechet_dist_to_padchest": round(fd_nih_raw, 3),
            "intensity_mean": round(float(nih_x_m1_1.mean().item()), 4),
            "intensity_std": round(float(nih_x_m1_1.std().item()), 4),
            "elapsed_s": round(time.time() - t_start, 2),
        }
    ]

    sdedit_vis_dict: dict[float, torch.Tensor] = {}
    vis_nih_idx = [0, 50, 100, 150]
    for t0, beta in [(0.65, 0.0), (0.75, 0.0), (0.85, 0.0), (0.75, 0.5)]:
        t_s = time.time()
        nih_proj = sdedit_batched(raw10_c, nih_x_m1_1, device, dtype, t0=t0, steps=3, high_pass_beta=beta, batch_size=64)
        if beta == 0.0:
            sdedit_vis_dict[t0] = nih_proj[vis_nih_idx]

        feats_p, logits_p = extract_xrv_features_and_logits(xrv_model, nih_proj, device)
        aucs_p = [
            float(roc_auc_score(nih_y[:, i].numpy(), logits_p[:, idx]))
            for i, idx in enumerate(nih_idx)
        ]
        nih_results.append(
            {
                "method": f"Source-Proj (K=3, beta={beta})",
                "t0": t0,
                "steps": 3,
                "high_pass_beta": beta,
                "macro_auroc": round(float(np.mean(aucs_p)), 4),
                "per_task_auroc": {name: round(auc, 4) for (name, _), auc in zip(tasks6, aucs_p)},
                "frechet_dist_to_padchest": round(frechet_distance(pc_feats_real, feats_p[:512]), 3),
                "intensity_mean": round(float(nih_proj.mean().item()), 4),
                "intensity_std": round(float(nih_proj.std().item()), 4),
                "elapsed_s": round(time.time() - t_s, 2),
            }
        )

    plot_sdedit_grid(nih_x_m1_1[vis_nih_idx], sdedit_vis_dict, ASSETS_DIR / "sdedit_nih_to_padchest.png")

    # 7. X-Raydar bounding-box preservation audit (N=979)
    xr_x_1024, xr_y, tasks5 = load_target_tensors("xraydar", num_workers=8)
    xr_x_m1_1 = xr_x_1024 / 1024.0
    xr_idx = [xrv_pathologies.index(p) for _, p in tasks5]

    xr_proj = sdedit_batched(raw10_c, xr_x_m1_1, device, dtype, t0=0.75, steps=3, high_pass_beta=0.0, batch_size=64)

    _, xr_logits_raw = extract_xrv_features_and_logits(xrv_model, xr_x_m1_1, device)
    _, xr_logits_proj = extract_xrv_features_and_logits(xrv_model, xr_proj, device)
    xr_auc_raw = [float(roc_auc_score(xr_y[:, i].numpy(), xr_logits_raw[:, idx])) for i, idx in enumerate(xr_idx)]
    xr_auc_proj = [float(roc_auc_score(xr_y[:, i].numpy(), xr_logits_proj[:, idx])) for i, idx in enumerate(xr_idx)]

    # Compute outside-vs-inside bbox edit ratio
    ann_path = DATA_ROOT / "xraydar/annotations.jsonl"
    bbox_ratios = []
    vis_xr_idx, vis_bboxes, vis_ratios = [], [], []
    with ann_path.open("r", encoding="utf-8") as f:
        for idx_img, line in enumerate(f):
            rec = json.loads(line)
            bbs = rec.get("bounding_boxes", [])
            if not bbs:
                continue
            with Image.open(DATA_ROOT / "xraydar" / rec["image_file"]) as im:
                w0, h0 = im.size
            mask = torch.zeros((224, 224), dtype=torch.bool)
            scaled_bbs = []
            for bb in bbs:
                x1 = max(0.0, float(bb["x_min"]) * 224.0 / w0)
                y1 = max(0.0, float(bb["y_min"]) * 224.0 / h0)
                x2 = min(224.0, float(bb["x_max"]) * 224.0 / w0)
                y2 = min(224.0, float(bb["y_max"]) * 224.0 / h0)
                scaled_bbs.append((x1, y1, x2, y2))
                mask[int(y1) : max(int(y1) + 1, int(y2)), int(x1) : max(int(x1) + 1, int(x2))] = True
            if mask.sum() == 0 or (~mask).sum() == 0:
                continue
            dx = (xr_proj[idx_img, 0] - xr_x_m1_1[idx_img, 0]).abs()
            in_mean = float(dx[mask].mean().item())
            out_mean = float(dx[~mask].mean().item())
            ratio = out_mean / (in_mean + 1e-8)
            bbox_ratios.append(ratio)
            if len(vis_xr_idx) < 4:
                vis_xr_idx.append(idx_img)
                vis_bboxes.append(scaled_bbs)
                vis_ratios.append(ratio)

    plot_xraydar_audit(xr_x_m1_1[vis_xr_idx], xr_proj[vis_xr_idx], vis_bboxes, vis_ratios, ASSETS_DIR / "xraydar_bbox_audit.png")

    summary = {
        "padchest_valid_intensity": {
            "mean": round(float(val_imgs.mean().item()), 4),
            "std": round(float(val_imgs.std().item()), 4),
        },
        "checkpoint_val_loss_64": {
            "epoch_010_raw_model": round(l_raw10, 5),
            "best_ep03_ema_model": round(l_ema03, 5),
        },
        "step_ablation": step_ablation,
        "padchest_to_nih": nih_results,
        "xraydar_audit": {
            "total_images": int(xr_x_m1_1.shape[0]),
            "images_with_bboxes": len(bbox_ratios),
            "preservation_ratio_mean": round(float(np.mean(bbox_ratios)), 4),
            "preservation_ratio_median": round(float(np.median(bbox_ratios)), 4),
            "macro_auroc_no_adapt": round(float(np.mean(xr_auc_raw)), 4),
            "macro_auroc_sdedit_t0_0.75": round(float(np.mean(xr_auc_proj)), 4),
            "per_task_no_adapt": {name: round(a, 4) for (name, _), a in zip(tasks5, xr_auc_raw)},
            "per_task_sdedit": {name: round(a, 4) for (name, _), a in zip(tasks5, xr_auc_proj)},
        },
    }
    (RUN_DIR / "report_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
