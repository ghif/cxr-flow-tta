#!/usr/bin/env python3
"""Stage 2: Evaluate locked validation-tuned TTA hyperparameters across all 24 cross-domain pairs."""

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

from evaluate_cowa_cross_domain import (  # noqa: E402
    ALL_TARGETS,
    WEIGHTS,
    compute_metrics,
    load_target_tensors,
)
from evaluate_tta_baselines_cross_domain import _evaluate_logits  # noqa: E402
from tta_common import (  # noqa: E402
    prepare_source_model,
    run_cotta,
    run_cowa,
    run_eata,
    run_rotta,
    run_tent,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-json",
        type=Path,
        default=OUTPUT_ROOT / "tta_val_tuning/best_configs.json",
    )
    parser.add_argument("--sources", nargs="+", default=list(WEIGHTS.keys()), choices=list(WEIGHTS.keys()))
    parser.add_argument("--targets", nargs="+", default=ALL_TARGETS, choices=ALL_TARGETS)
    parser.add_argument("--algos", nargs="+", default=["tent", "cowa", "eata"], choices=["tent", "cowa", "eata", "cotta", "rotta"])
    parser.add_argument("--device", default="tpu", choices=["tpu", "cpu"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int, default=0, help="If > 0, truncate each loader for smoke testing.")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT / "tta_tuned_cross_domain")
    args = parser.parse_args()

    cfg_payload = json.loads(args.config_json.read_text(encoding="utf-8"))
    best_configs: dict[str, dict] = cfg_payload["best_configs"]

    if args.device == "tpu":
        import torch_tpu  # noqa: F401
        device = torch.device("tpu")
    else:
        device = torch.device("cpu")
    torch.set_num_threads(32)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    pair_details: dict[str, dict] = {}

    for tgt in args.targets:
        images, labels, tasks = load_target_tensors(tgt, num_workers=args.num_workers)
        if args.max_batches > 0:
            cap = args.max_batches * args.batch_size
            images = images[:cap]
            labels = labels[:cap]
        ds = TensorDataset(images, labels)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
        print(f"[test] target={tgt} n={len(ds)} batches={len(loader)}", flush=True)

        for src in args.sources:
            pair_key = f"{src}_to_{tgt}"
            regime = "in_domain" if src == tgt or (src == "mimic_ch" and tgt == "mimic_cxr") else "cross_domain"
            base_cpu, class_indices, thresh_dev = prepare_source_model(src, tasks, device)

            m0 = copy.deepcopy(base_cpu).to(device)
            t0 = time.perf_counter()
            yb, sb = _evaluate_logits(m0, loader, class_indices, device)
            no_adapt_dt = time.perf_counter() - t0
            no_adapt_metrics = compute_metrics(yb, sb, tasks)
            no_adapt_auc = no_adapt_metrics["_macro"]["macro_auroc"]
            del m0

            pair_entry: dict = {
                "source": src,
                "target": tgt,
                "regime": regime,
                "n": len(ds),
                "no_adapt": {"macro_auroc": no_adapt_auc, "seconds": round(no_adapt_dt, 2)},
            }

            for algo in args.algos:
                cfg = best_configs[algo]
                m = copy.deepcopy(base_cpu).to(device)
                th = thresh_dev if cfg["use_opnorm"] else None
                t0 = time.perf_counter()
                if algo == "tent":
                    y, s = run_tent(m, loader, class_indices, th, device, lr=float(cfg["lr"]), seed=args.seed)
                elif algo == "cowa":
                    y, s = run_cowa(m, loader, class_indices, th, device, lr=float(cfg["lr"]), seed=args.seed)
                elif algo == "cotta":
                    y, s = run_cotta(m, loader, class_indices, th, device, lr=float(cfg["lr"]), seed=args.seed)
                elif algo == "rotta":
                    y, s = run_rotta(m, loader, class_indices, th, device, lr=float(cfg["lr"]), seed=args.seed)
                else:
                    y, s = run_eata(
                        m,
                        loader,
                        class_indices,
                        th,
                        device,
                        lr=float(cfg["lr"]),
                        fisher_alpha=float(cfg["fisher_alpha"]),
                        seed=args.seed,
                    )
                dt = time.perf_counter() - t0
                metrics = compute_metrics(y, s, tasks)
                auc = metrics["_macro"]["macro_auroc"]
                delta = auc - no_adapt_auc
                pair_entry[algo] = {
                    "config": cfg["config"],
                    "macro_auroc": auc,
                    "delta": delta,
                    "seconds": round(dt, 2),
                }
                row = {
                    "pair": pair_key,
                    "source": src,
                    "target": tgt,
                    "regime": regime,
                    "n": len(ds),
                    "algo": algo,
                    "config": cfg["config"],
                    "no_adapt": round(no_adapt_auc, 6),
                    "auroc": round(auc, 6),
                    "delta": round(delta, 6),
                    "seconds": round(dt, 2),
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
                del m

            pair_details[pair_key] = pair_entry
            del base_cpu
        del images, labels, ds, loader

    df = pd.DataFrame(rows)
    csv_path = args.out_dir / "summary.csv"
    df.to_csv(csv_path, index=False)

    cross_df = df[df["regime"] == "cross_domain"]
    agg = {}
    for algo, g in cross_df.groupby("algo"):
        agg[str(algo)] = {
            "config": best_configs[str(algo)]["config"],
            "cross_domain_mean_auroc": round(float(g["auroc"].mean()), 4),
            "cross_domain_std_auroc": round(float(g["auroc"].std(ddof=1)), 4),
            "cross_domain_mean_delta": round(float(g["delta"].mean()), 4),
            "wins_over_no_adapt": int((g["delta"] > 0).sum()),
            "total_cross_domain_pairs": int(len(g)),
        }

    summary_payload = {
        "config_source": str(args.config_json),
        "best_configs": best_configs,
        "cross_domain_summary": agg,
        "pairs": pair_details,
    }
    json_path = args.out_dir / "summary.json"
    json_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[test] saved {csv_path} and {json_path}", flush=True)


if __name__ == "__main__":
    main()
