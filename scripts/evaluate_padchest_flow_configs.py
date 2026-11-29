#!/usr/bin/env python3
"""Evaluate standalone Rectified Flow SDEdit configurations (no AdaBN/CoWA mixing).

Sweeps:
  - Family A: Noise level (t0) and Euler step count (K)
  - Family B: Layer 1 high-pass edge anchoring (high_pass_beta, high_pass_sigma)
  - Family C: Layer 3 logit & probability blending (alpha)
  - Family D: FiLM canonical acquisition conditioning (PA + DX) with CFG
  - Family E: Multi-seed SDEdit averaging (M=4) on top-2 configs
  - Family F: Layer 2 classifier logit-preservation guidance (gamma_path > 0)

Also evaluates top-3 NIH configurations on X-Raydar (N=979) with bbox preservation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
import torchxrayvision as xrv

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evaluate_cowa_cross_domain import DEFAULT_WEIGHTS_CACHE, load_target_tensors  # noqa: E402
from evaluate_padchest_flow_report import (  # noqa: E402
    XrvFeatureAndLogits,
    extract_xrv_features_and_logits,
    frechet_distance,
    load_unet_from_ckpt,
)
from flow_tta.data.padchest import PadChestFlowDataset  # noqa: E402
from flow_tta.flow.rectified_flow import sdedit_project  # noqa: E402
from flow_tta.paths import DATA_ROOT, OUTPUT_ROOT  # noqa: E402


def resolve_device(requested: str) -> tuple[torch.device, torch.dtype]:
    if requested == "auto":
        try:
            import torch_tpu  # noqa: F401

            return torch.device("tpu"), torch.bfloat16
        except Exception:
            return torch.device("cpu"), torch.float32
    if requested == "tpu":
        import torch_tpu  # noqa: F401

        return torch.device("tpu"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def compute_aucs(y_true: np.ndarray, scores: np.ndarray, task_indices: list[int], tasks: list[tuple[str, str]]) -> tuple[float, dict[str, float]]:
    aucs = [float(roc_auc_score(y_true[:, i], scores[:, idx])) for i, idx in enumerate(task_indices)]
    return round(float(np.mean(aucs)), 4), {name: round(a, 4) for (name, _), a in zip(tasks, aucs)}


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def run_sdedit_batched(
    model: nn.Module,
    imgs_m1_1: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    *,
    t0: float,
    steps: int,
    high_pass_beta: float = 0.0,
    high_pass_sigma: float = 2.0,
    cond_tuple: tuple[int, int, int] | None = None,
    cfg_scale: float = 1.0,
    classifier_fn: nn.Module | None = None,
    gamma_path: float = 0.0,
    seed_offset: int = 42,
    batch_size: int = 64,
) -> torch.Tensor:
    """Fixed-batch SDEdit projection (pads final batch for static-shape TPU compilation)."""
    out_chunks = []
    n = imgs_m1_1.shape[0]
    cond_base = (
        torch.tensor(cond_tuple, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
        if cond_tuple is not None
        else None
    )
    for i in range(0, n, batch_size):
        chunk = imgs_m1_1[i : i + batch_size]
        cur = chunk.shape[0]
        if cur < batch_size:
            pad = torch.zeros((batch_size - cur, *chunk.shape[1:]), dtype=chunk.dtype)
            chunk = torch.cat((chunk, pad), dim=0)
        xb = chunk.to(device, dtype=dtype)
        torch.manual_seed(seed_offset + i)
        proj = sdedit_project(
            model,
            xb,
            t0=t0,
            steps=steps,
            cond=cond_base,
            cfg_scale=cfg_scale,
            high_pass_beta=high_pass_beta,
            high_pass_sigma=high_pass_sigma,
            classifier=classifier_fn,
            gamma_path=gamma_path,
        )
        out_chunks.append(proj[:cur].float().cpu())
    return torch.cat(out_chunks, dim=0)


def evaluate_config(
    name: str,
    family: str,
    flow_model: nn.Module,
    xrv_wrapper: nn.Module,
    x_m1_1: torch.Tensor,
    y_np: np.ndarray,
    logits_raw: np.ndarray,
    pc_feats_real: np.ndarray,
    task_indices: list[int],
    tasks: list[tuple[str, str]],
    device: torch.device,
    dtype: torch.dtype,
    *,
    t0: float,
    steps: int,
    high_pass_beta: float = 0.0,
    high_pass_sigma: float = 2.0,
    cond_tuple: tuple[int, int, int] | None = None,
    cfg_scale: float = 1.0,
    num_seeds: int = 1,
    classifier_fn: nn.Module | None = None,
    gamma_path: float = 0.0,
    batch_size: int = 64,
    blend_alphas: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75),
) -> tuple[list[dict], np.ndarray]:
    """Run one SDEdit configuration and record both standalone (alpha=1.0) and Layer 3 blends."""
    t_start = time.time()
    logits_acc = np.zeros_like(logits_raw, dtype=np.float64)
    feats_first: np.ndarray | None = None
    for s in range(num_seeds):
        proj = run_sdedit_batched(
            flow_model,
            x_m1_1,
            device,
            dtype,
            t0=t0,
            steps=steps,
            high_pass_beta=high_pass_beta,
            high_pass_sigma=high_pass_sigma,
            cond_tuple=cond_tuple,
            cfg_scale=cfg_scale,
            classifier_fn=classifier_fn,
            gamma_path=gamma_path,
            seed_offset=42 + s * 100000,
            batch_size=batch_size,
        )
        feats_p, logits_p = extract_xrv_features_and_logits(xrv_wrapper, proj, device, batch_size=batch_size)
        logits_acc += logits_p
        if feats_first is None:
            feats_first = feats_p
    logits_mean = (logits_acc / num_seeds).astype(np.float32)
    elapsed = round(time.time() - t_start, 2)

    macro_raw, _ = compute_aucs(y_np, logits_raw, task_indices, tasks)
    macro_proj, per_task_proj = compute_aucs(y_np, logits_mean, task_indices, tasks)
    fd = round(frechet_distance(pc_feats_real, feats_first[:512]), 3) if feats_first is not None else None

    rows: list[dict] = [
        {
            "name": name,
            "family": family,
            "t0": t0,
            "steps": steps,
            "high_pass_beta": high_pass_beta,
            "high_pass_sigma": high_pass_sigma,
            "cond": str(cond_tuple) if cond_tuple is not None else "None",
            "cfg_scale": cfg_scale,
            "num_seeds": num_seeds,
            "gamma_path": gamma_path,
            "alpha": 1.0,
            "blend_space": "none",
            "macro_auroc": macro_proj,
            "delta_vs_no_adapt": round(macro_proj - macro_raw, 4),
            "per_task_auroc": per_task_proj,
            "frechet_dist_to_padchest": fd,
            "elapsed_s": elapsed,
        }
    ]

    probs_raw = sigmoid_np(logits_raw)
    probs_proj = sigmoid_np(logits_mean)
    for alpha in blend_alphas:
        for space, scores in [
            ("logit", (1.0 - alpha) * logits_raw + alpha * logits_mean),
            ("prob", (1.0 - alpha) * probs_raw + alpha * probs_proj),
        ]:
            m_auc, pt_auc = compute_aucs(y_np, scores, task_indices, tasks)
            rows.append(
                {
                    "name": f"{name} + blend({space}, a={alpha})",
                    "family": f"{family}+Layer3",
                    "t0": t0,
                    "steps": steps,
                    "high_pass_beta": high_pass_beta,
                    "high_pass_sigma": high_pass_sigma,
                    "cond": str(cond_tuple) if cond_tuple is not None else "None",
                    "cfg_scale": cfg_scale,
                    "num_seeds": num_seeds,
                    "gamma_path": gamma_path,
                    "alpha": alpha,
                    "blend_space": space,
                    "macro_auroc": m_auc,
                    "delta_vs_no_adapt": round(m_auc - macro_raw, 4),
                    "per_task_auroc": pt_auc,
                    "frechet_dist_to_padchest": fd,
                    "elapsed_s": 0.0,
                }
            )
    return rows, logits_mean


def compute_xraydar_bbox_ratio(xr_x_m1_1: torch.Tensor, xr_proj: torch.Tensor) -> tuple[float, float]:
    ann_path = DATA_ROOT / "xraydar/annotations.jsonl"
    bbox_ratios = []
    with ann_path.open("r", encoding="utf-8") as f:
        for idx_img, line in enumerate(f):
            if idx_img >= xr_x_m1_1.shape[0]:
                break
            rec = json.loads(line)
            bbs = rec.get("bounding_boxes", [])
            if not bbs:
                continue
            with Image.open(DATA_ROOT / "xraydar" / rec["image_file"]) as im:
                w0, h0 = im.size
            mask = torch.zeros((224, 224), dtype=torch.bool)
            for bb in bbs:
                x1 = max(0.0, float(bb["x_min"]) * 224.0 / w0)
                y1 = max(0.0, float(bb["y_min"]) * 224.0 / h0)
                x2 = min(224.0, float(bb["x_max"]) * 224.0 / w0)
                y2 = min(224.0, float(bb["y_max"]) * 224.0 / h0)
                mask[int(y1) : max(int(y1) + 1, int(y2)), int(x1) : max(int(x1) + 1, int(x2))] = True
            if mask.sum() == 0 or (~mask).sum() == 0:
                continue
            diff_map = (xr_proj[idx_img, 0] - xr_x_m1_1[idx_img, 0]).abs()
            bbox_ratios.append(float(diff_map[~mask].mean() / (diff_map[mask].mean() + 1e-8)))
    return round(float(np.mean(bbox_ratios)), 4), round(float(np.median(bbox_ratios)), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "tpu", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit NIH/X-Raydar samples for smoke testing.")
    parser.add_argument("--skip-tier2", action="store_true", help="Skip Layer 2 (gamma_path > 0) autograd sweep.")
    parser.add_argument("--tier2-samples", type=int, default=2048, help="Sample count for Tier 2 gamma_path sweep.")
    args = parser.parse_args()

    device, dtype = resolve_device(args.device)
    run_dir = OUTPUT_ROOT / "padchest_rectified_flow_path_b"
    out_dir = OUTPUT_ROOT / "padchest_flow_config_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads((run_dir / "config.json").read_text())
    raw10 = load_unet_from_ckpt(run_dir / "epoch_010.pt", "model", config, device, dtype)

    xrv_base = (
        xrv.models.DenseNet(weights="densenet121-res224-pc", cache_dir=str(DEFAULT_WEIGHTS_CACHE))
        .to(device, dtype=dtype)
        .eval()
    )
    for p in xrv_base.parameters():
        p.requires_grad_(False)
    xrv_pathologies = list(xrv_base.pathologies)
    xrv_wrapper = XrvFeatureAndLogits(xrv_base).eval()

    if device.type == "tpu":
        raw10_eval = torch.compile(raw10, backend="tpu", dynamic=False)
        xrv_eval = torch.compile(xrv_wrapper, backend="tpu", dynamic=False)
    else:
        raw10_eval = raw10
        xrv_eval = xrv_wrapper

    # Reference PadChest validation features for Fréchet Distance
    val_ds = PadChestFlowDataset(
        split="valid",
        return_cond=False,
        manufacturer_vocab=config["manufacturer_vocab"],
        max_samples=256,
    )
    val_imgs = torch.cat([b for b in DataLoader(val_ds, batch_size=32, shuffle=False, drop_last=True)], dim=0)
    pc_feats_real, _ = extract_xrv_features_and_logits(xrv_eval, val_imgs, device, batch_size=args.batch_size)

    # Load NIH test split
    nih_cache = REPO / "cache/nih_test_224.pt"
    if nih_cache.is_file():
        cached = torch.load(nih_cache, map_location="cpu", weights_only=False)
        nih_x_1024, nih_y, tasks6 = cached["x"], cached["y"], cached["tasks"]
    else:
        nih_x_1024, nih_y, tasks6 = load_target_tensors("nih", num_workers=8)
    if args.max_samples is not None:
        nih_x_1024 = nih_x_1024[: args.max_samples]
        nih_y = nih_y[: args.max_samples]
    nih_x_m1_1 = nih_x_1024 / 1024.0
    nih_y_np = nih_y.numpy()
    nih_idx = [xrv_pathologies.index(p) for _, p in tasks6]

    t0_s = time.time()
    nih_feats_raw, nih_logits_raw = extract_xrv_features_and_logits(xrv_eval, nih_x_m1_1, device, batch_size=args.batch_size)
    macro_raw, per_task_raw = compute_aucs(nih_y_np, nih_logits_raw, nih_idx, tasks6)
    fd_raw = round(frechet_distance(pc_feats_real, nih_feats_raw[:512]), 3)

    all_rows: list[dict] = [
        {
            "name": "No Adapt.",
            "family": "Baseline",
            "t0": None,
            "steps": 0,
            "high_pass_beta": 0.0,
            "high_pass_sigma": 0.0,
            "cond": "None",
            "cfg_scale": 1.0,
            "num_seeds": 0,
            "gamma_path": 0.0,
            "alpha": 0.0,
            "blend_space": "none",
            "macro_auroc": macro_raw,
            "delta_vs_no_adapt": 0.0,
            "per_task_auroc": per_task_raw,
            "frechet_dist_to_padchest": fd_raw,
            "elapsed_s": round(time.time() - t0_s, 2),
        }
    ]
    print(f"[Baseline] No Adapt. macro_auroc={macro_raw:.4f}, FD={fd_raw:.3f}", flush=True)

    # Family A: Noise & Step-count sweep (cond=None, beta=0.0)
    family_a_configs = [
        (0.85, 4),
        (0.88, 1), (0.88, 2), (0.88, 3),
        (0.90, 1), (0.90, 2), (0.90, 3),
        (0.92, 1), (0.92, 2), (0.92, 3),
        (0.95, 1), (0.95, 2),
    ]
    # Family B: Layer 1 High-Pass Anchoring
    family_b_configs = [
        (0.85, 3, 0.5, 2.0),
        (0.85, 3, 0.75, 2.0),
        (0.85, 3, 0.9, 2.0),
        (0.90, 2, 0.5, 2.0),
        (0.90, 2, 0.75, 2.0),
        (0.85, 3, 0.75, 1.0),
        (0.85, 3, 0.75, 4.0),
    ]
    # Family D: FiLM Canonical Acquisition Conditioning (PA=1, DX=2, null=0)
    family_d_configs = [
        (0.85, 3, 0.5, 2.0, (1, 2, 0), 1.0),
        (0.85, 3, 0.5, 2.0, (1, 2, 0), 1.5),
        (0.90, 2, 0.5, 2.0, (1, 2, 0), 1.0),
    ]

    standalone_candidates: list[dict] = []

    for t0, steps in family_a_configs:
        rows, _ = evaluate_config(
            f"A: t0={t0}, K={steps}",
            "A_NoiseSteps",
            raw10_eval,
            xrv_eval,
            nih_x_m1_1,
            nih_y_np,
            nih_logits_raw,
            pc_feats_real,
            nih_idx,
            tasks6,
            device,
            dtype,
            t0=t0,
            steps=steps,
            batch_size=args.batch_size,
        )
        all_rows.extend(rows)
        standalone_candidates.append(rows[0])
        print(f"  {rows[0]['name']}: alpha=1.0 -> {rows[0]['macro_auroc']:.4f} | best blend -> {max(r['macro_auroc'] for r in rows):.4f}", flush=True)

    for t0, steps, beta, sigma in family_b_configs:
        rows, _ = evaluate_config(
            f"B: t0={t0}, K={steps}, beta={beta}, sig={sigma}",
            "B_Layer1_HighPass",
            raw10_eval,
            xrv_eval,
            nih_x_m1_1,
            nih_y_np,
            nih_logits_raw,
            pc_feats_real,
            nih_idx,
            tasks6,
            device,
            dtype,
            t0=t0,
            steps=steps,
            high_pass_beta=beta,
            high_pass_sigma=sigma,
            batch_size=args.batch_size,
        )
        all_rows.extend(rows)
        standalone_candidates.append(rows[0])
        print(f"  {rows[0]['name']}: alpha=1.0 -> {rows[0]['macro_auroc']:.4f} | best blend -> {max(r['macro_auroc'] for r in rows):.4f}", flush=True)

    for t0, steps, beta, sigma, cond_t, cfg in family_d_configs:
        rows, _ = evaluate_config(
            f"D: t0={t0}, K={steps}, beta={beta}, cond=PA+DX, cfg={cfg}",
            "D_FiLM_Cond",
            raw10_eval,
            xrv_eval,
            nih_x_m1_1,
            nih_y_np,
            nih_logits_raw,
            pc_feats_real,
            nih_idx,
            tasks6,
            device,
            dtype,
            t0=t0,
            steps=steps,
            high_pass_beta=beta,
            high_pass_sigma=sigma,
            cond_tuple=cond_t,
            cfg_scale=cfg,
            batch_size=args.batch_size,
        )
        all_rows.extend(rows)
        standalone_candidates.append(rows[0])
        print(f"  {rows[0]['name']}: alpha=1.0 -> {rows[0]['macro_auroc']:.4f} | best blend -> {max(r['macro_auroc'] for r in rows):.4f}", flush=True)

    # Family E: Multi-seed averaging (M=4) on top-2 standalone candidates
    top2 = sorted(standalone_candidates, key=lambda r: r["macro_auroc"], reverse=True)[:2]
    for cand in top2:
        cond_val = (1, 2, 0) if cand["cond"] != "None" else None
        rows, _ = evaluate_config(
            f"E(M=4): {cand['name']}",
            "E_MultiSeed",
            raw10_eval,
            xrv_eval,
            nih_x_m1_1,
            nih_y_np,
            nih_logits_raw,
            pc_feats_real,
            nih_idx,
            tasks6,
            device,
            dtype,
            t0=cand["t0"],
            steps=cand["steps"],
            high_pass_beta=cand["high_pass_beta"],
            high_pass_sigma=cand["high_pass_sigma"],
            cond_tuple=cond_val,
            cfg_scale=cand["cfg_scale"],
            num_seeds=4,
            batch_size=args.batch_size,
        )
        all_rows.extend(rows)
        print(f"  {rows[0]['name']}: alpha=1.0 -> {rows[0]['macro_auroc']:.4f} | best blend -> {max(r['macro_auroc'] for r in rows):.4f}", flush=True)

    # Family F: Tier 2 Layer 2 Logit-Preservation Guidance (gamma_path > 0) on subset
    tier2_rows: list[dict] = []
    if not args.skip_tier2:
        n_t2 = min(args.tier2_samples, nih_x_m1_1.shape[0])
        t2_x = nih_x_m1_1[:n_t2]
        t2_y = nih_y_np[:n_t2]
        t2_logits_raw = nih_logits_raw[:n_t2]
        t2_raw_auc, _ = compute_aucs(t2_y, t2_logits_raw, nih_idx, tasks6)
        tier2_rows.append({"name": f"No Adapt. (N={n_t2})", "gamma_path": 0.0, "macro_auroc": t2_raw_auc, "delta_vs_no_adapt": 0.0})

        def xrv_logits_fn(img_m1_1: torch.Tensor) -> torch.Tensor:
            _, logits = xrv_wrapper(img_m1_1 * 1024.0)
            return logits[:, nih_idx]

        for gamma in (0.05, 0.1, 0.25):
            rows_t2, _ = evaluate_config(
                f"F(N={n_t2}): t0=0.80, K=3, beta=0.5, gamma={gamma}",
                "F_Layer2_Guidance",
                raw10,
                xrv_eval,
                t2_x,
                t2_y,
                t2_logits_raw,
                pc_feats_real,
                nih_idx,
                tasks6,
                device,
                dtype,
                t0=0.80,
                steps=3,
                high_pass_beta=0.5,
                classifier_fn=xrv_logits_fn,
                gamma_path=gamma,
                batch_size=args.batch_size,
            )
            tier2_rows.extend(rows_t2)
            print(f"  {rows_t2[0]['name']}: alpha=1.0 -> {rows_t2[0]['macro_auroc']:.4f} (raw={t2_raw_auc:.4f})", flush=True)

    # Evaluate top-3 standalone (alpha=1.0) NIH configs on X-Raydar (N=979)
    xr_x_1024, xr_y, tasks5 = load_target_tensors("xraydar", num_workers=8)
    if args.max_samples is not None:
        xr_x_1024 = xr_x_1024[: args.max_samples]
        xr_y = xr_y[: args.max_samples]
    xr_x_m1_1 = xr_x_1024 / 1024.0
    xr_y_np = xr_y.numpy()
    xr_idx = [xrv_pathologies.index(p) for _, p in tasks5]
    _, xr_logits_raw = extract_xrv_features_and_logits(xrv_eval, xr_x_m1_1, device, batch_size=args.batch_size)
    xr_macro_raw, xr_pt_raw = compute_aucs(xr_y_np, xr_logits_raw, xr_idx, tasks5)

    xraydar_results: list[dict] = [
        {"name": "No Adapt.", "macro_auroc": xr_macro_raw, "delta_vs_no_adapt": 0.0, "per_task_auroc": xr_pt_raw}
    ]
    top3_nih = sorted(standalone_candidates, key=lambda r: r["macro_auroc"], reverse=True)[:3]
    for cand in top3_nih:
        cond_val = (1, 2, 0) if cand["cond"] != "None" else None
        xr_proj = run_sdedit_batched(
            raw10_eval,
            xr_x_m1_1,
            device,
            dtype,
            t0=cand["t0"],
            steps=cand["steps"],
            high_pass_beta=cand["high_pass_beta"],
            high_pass_sigma=cand["high_pass_sigma"],
            cond_tuple=cond_val,
            cfg_scale=cand["cfg_scale"],
            batch_size=args.batch_size,
        )
        _, xr_logits_p = extract_xrv_features_and_logits(xrv_eval, xr_proj, device, batch_size=args.batch_size)
        xr_m_p, xr_pt_p = compute_aucs(xr_y_np, xr_logits_p, xr_idx, tasks5)
        mean_r, med_r = compute_xraydar_bbox_ratio(xr_x_m1_1, xr_proj)
        xraydar_results.append(
            {
                "name": cand["name"],
                "macro_auroc": xr_m_p,
                "delta_vs_no_adapt": round(xr_m_p - xr_macro_raw, 4),
                "per_task_auroc": xr_pt_p,
                "bbox_ratio_mean": mean_r,
                "bbox_ratio_median": med_r,
            }
        )

    # Save outputs
    df = pd.DataFrame(all_rows).sort_values("macro_auroc", ascending=False)
    df.to_csv(out_dir / "comparison.csv", index=False)
    (out_dir / "results.json").write_text(
        json.dumps(
            {
                "nih_full": all_rows,
                "nih_tier2_subset": tier2_rows,
                "xraydar_top3": xraydar_results,
            },
            indent=2,
        )
    )
    print(f"Saved results to {out_dir}")


if __name__ == "__main__":
    main()
