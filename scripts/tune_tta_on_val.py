#!/usr/bin/env python3
"""Stage 1: Tune TTA hyperparameters exclusively on disjoint validation splits (CheXpert val + PadChest valid)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flow_tta.paths import OUTPUT_ROOT  # noqa: E402

from evaluate_cowa_cross_domain import compute_metrics  # noqa: E402
from evaluate_tta_baselines_cross_domain import _evaluate_logits  # noqa: E402
from tta_common import (  # noqa: E402
    get_chexpert_split_paths,
    get_padchest_split_ids,
    load_chexpert_split,
    load_padchest_split,
    prepare_source_model,
    run_cotta,
    run_cowa,
    run_eata,
    run_rotta,
    run_tent,
)

VAL_PAIRS = [
    ("padchest", "chexpert_val"),
    ("nih", "chexpert_val"),
    ("mimic_ch", "chexpert_val"),
    ("chexpert", "padchest_valid"),
    ("nih", "padchest_valid"),
    ("mimic_ch", "padchest_valid"),
]


def build_grid(algos: list[str]) -> list[dict]:
    grid: list[dict] = []
    if "tent" in algos:
        for lr in (1e-4, 5e-5, 2e-5):
            for use_opnorm in (False, True):
                tag = "opnorm" if use_opnorm else "uncal"
                grid.append({"config": f"tent_lr{lr:.0e}_{tag}", "algo": "tent", "lr": lr, "use_opnorm": use_opnorm, "fisher_alpha": None})
    if "cowa" in algos:
        for lr in (1e-4, 5e-5, 2e-5):
            for use_opnorm in (False, True):
                tag = "opnorm" if use_opnorm else "uncal"
                grid.append({"config": f"cowa_lr{lr:.0e}_{tag}", "algo": "cowa", "lr": lr, "use_opnorm": use_opnorm, "fisher_alpha": None})
    if "eata" in algos:
        for lr in (1e-4, 5e-5):
            for fa in (50.0, 500.0):
                grid.append({"config": f"eata_lr{lr:.0e}_fa{int(fa)}_opnorm", "algo": "eata", "lr": lr, "use_opnorm": True, "fisher_alpha": fa})
    if "cotta" in algos:
        for lr in (1e-3, 1e-4, 5e-5):
            for use_opnorm in (False, True):
                tag = "opnorm" if use_opnorm else "uncal"
                grid.append({"config": f"cotta_lr{lr:.0e}_{tag}", "algo": "cotta", "lr": lr, "use_opnorm": use_opnorm, "fisher_alpha": None})
    if "rotta" in algos:
        for lr in (1e-3, 1e-4, 5e-5):
            for use_opnorm in (False, True):
                tag = "opnorm" if use_opnorm else "uncal"
                grid.append({"config": f"rotta_lr{lr:.0e}_{tag}", "algo": "rotta", "lr": lr, "use_opnorm": use_opnorm, "fisher_alpha": None})
    return grid


def assert_no_val_test_overlap() -> None:
    """Fail fast if validation splits share any image with the corresponding test splits."""
    chex_overlap = get_chexpert_split_paths("val") & get_chexpert_split_paths("test")
    assert not chex_overlap, f"CheXpert val/test overlap detected: {len(chex_overlap)} paths"
    pc_overlap = get_padchest_split_ids("valid") & get_padchest_split_ids("test")
    assert not pc_overlap, f"PadChest valid/test overlap detected: {len(pc_overlap)} IDs"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algos", nargs="+", default=["tent", "cowa", "eata"], choices=["tent", "cowa", "eata", "cotta", "rotta"])
    parser.add_argument("--device", default="tpu", choices=["tpu", "cpu"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int, default=0, help="If > 0, truncate each val loader for smoke testing.")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT / "tta_val_tuning")
    args = parser.parse_args()

    assert_no_val_test_overlap()

    if args.device == "tpu":
        import torch_tpu  # noqa: F401
        device = torch.device("tpu")
    else:
        device = torch.device("cpu")
    torch.set_num_threads(32)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    grid = build_grid(args.algos)

    by_target: dict[str, list[str]] = {}
    for src, tgt in VAL_PAIRS:
        by_target.setdefault(tgt, []).append(src)

    rows: list[dict] = []
    for tgt, srcs in by_target.items():
        if tgt == "chexpert_val":
            images, labels, tasks = load_chexpert_split("val", num_workers=args.num_workers)
        elif tgt == "padchest_valid":
            images, labels, tasks = load_padchest_split("valid", num_workers=args.num_workers)
        else:
            raise ValueError(f"Unsupported validation target: {tgt}")

        if args.max_batches > 0:
            cap = args.max_batches * args.batch_size
            images = images[:cap]
            labels = labels[:cap]

        ds = TensorDataset(images, labels)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
        print(f"[val] target={tgt} n={len(ds)} batches={len(loader)}", flush=True)

        for src in srcs:
            base_cpu, class_indices, thresh_dev = prepare_source_model(src, tasks, device)
            m0 = copy.deepcopy(base_cpu).to(device)
            yb, sb = _evaluate_logits(m0, loader, class_indices, device)
            no_adapt_auc = compute_metrics(yb, sb, tasks)["_macro"]["macro_auroc"]
            del m0

            for cfg in grid:
                m = copy.deepcopy(base_cpu).to(device)
                th = thresh_dev if cfg["use_opnorm"] else None
                t0 = time.perf_counter()
                if cfg["algo"] == "tent":
                    y, s = run_tent(m, loader, class_indices, th, device, lr=cfg["lr"], seed=args.seed)
                elif cfg["algo"] == "cowa":
                    y, s = run_cowa(m, loader, class_indices, th, device, lr=cfg["lr"], seed=args.seed)
                elif cfg["algo"] == "cotta":
                    y, s = run_cotta(m, loader, class_indices, th, device, lr=cfg["lr"], seed=args.seed)
                elif cfg["algo"] == "rotta":
                    y, s = run_rotta(m, loader, class_indices, th, device, lr=cfg["lr"], seed=args.seed)
                else:
                    y, s = run_eata(
                        m,
                        loader,
                        class_indices,
                        th,
                        device,
                        lr=cfg["lr"],
                        fisher_alpha=float(cfg["fisher_alpha"]),
                        seed=args.seed,
                    )
                dt = time.perf_counter() - t0
                auc = compute_metrics(y, s, tasks)["_macro"]["macro_auroc"]
                row = {
                    "pair": f"{src}_to_{tgt}",
                    "source": src,
                    "target": tgt,
                    "algo": cfg["algo"],
                    "config": cfg["config"],
                    "lr": cfg["lr"],
                    "use_opnorm": cfg["use_opnorm"],
                    "fisher_alpha": cfg["fisher_alpha"],
                    "no_adapt": round(no_adapt_auc, 6),
                    "auroc": round(auc, 6),
                    "delta": round(auc - no_adapt_auc, 6),
                    "seconds": round(dt, 2),
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
                del m
            del base_cpu
        del images, labels, ds, loader

    df = pd.DataFrame(rows)
    csv_path = args.out_dir / "val_grid_results.csv"
    df.to_csv(csv_path, index=False)

    # Select one winning global config per algorithm: max mean delta, tie-broken by min delta.
    best_configs: dict[str, dict] = {}
    summary_rows: list[dict] = []
    for algo, algo_df in df.groupby("algo"):
        agg = (
            algo_df.groupby(["config", "lr", "use_opnorm"], dropna=False)
            .agg(
                mean_auroc=("auroc", "mean"),
                mean_delta=("delta", "mean"),
                min_delta=("delta", "min"),
                max_delta=("delta", "max"),
                mean_seconds=("seconds", "mean"),
            )
            .reset_index()
            .sort_values(by=["mean_delta", "min_delta"], ascending=[False, False])
        )
        winner_cfg_name = str(agg.iloc[0]["config"])
        winner_meta = next(c for c in grid if c["config"] == winner_cfg_name)
        best_configs[str(algo)] = {
            **winner_meta,
            "val_mean_auroc": round(float(agg.iloc[0]["mean_auroc"]), 6),
            "val_mean_delta": round(float(agg.iloc[0]["mean_delta"]), 6),
            "val_min_delta": round(float(agg.iloc[0]["min_delta"]), 6),
        }
        summary_rows.extend(agg.assign(algo=algo).to_dict(orient="records"))

    best_payload = {
        "protocol": "Stage 1 validation-only selection (CheXpert val + PadChest valid; 6 cross-domain pairs)",
        "val_pairs": [f"{s}_to_{t}" for s, t in VAL_PAIRS],
        "best_configs": best_configs,
        "leaderboard": summary_rows,
    }
    best_path = args.out_dir / "best_configs.json"
    best_path.write_text(json.dumps(best_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[val] saved {csv_path} and {best_path}", flush=True)


if __name__ == "__main__":
    main()
