#!/usr/bin/env python3
"""Shared dataset loaders, TorchTPU-safe op_norm, and parameterized TTA runners."""

from __future__ import annotations

import ast
import copy
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchxrayvision as xrv

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flow_tta.paths import DATA_ROOT, SPLIT_DIR  # noqa: E402
from evaluate_cowa_cross_domain import (  # noqa: E402
    ALL_TARGETS,
    CoWATorchTPU,
    DEFAULT_WEIGHTS_CACHE,
    TASKS_6,
    WEIGHTS,
    _load_images_parallel,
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


def get_chexpert_split_paths(split: Literal["val", "test"]) -> set[str]:
    """Return raw `path_preproc` strings for a CheXpert split (used for leakage checks)."""
    csv_path = SPLIT_DIR / f"chexpert.sample.{split}.csv"
    df = pd.read_csv(csv_path, usecols=["path_preproc"])
    return set(df["path_preproc"].astype(str))


def get_padchest_split_ids(split: Literal["valid", "test"]) -> set[str]:
    """Return `ImageID` strings for a PadChest manifest split (used for leakage checks)."""
    manifest = DATA_ROOT / "padchest/input-stage/images-224/padchest-stage-manifest.jsonl"
    ids: set[str] = set()
    with manifest.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("kind") == "item" and rec.get("split") == split:
                ids.add(str(rec["image_id"]))
    return ids


def load_chexpert_split(
    split: Literal["val", "test"],
    num_workers: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[str, str]]]:
    """Load CheXpert `val` or `test` tensors with identical preprocessing."""
    if split == "test":
        return load_target_tensors("chexpert", num_workers=num_workers)

    csv_path = SPLIT_DIR / "chexpert.sample.val.csv"
    hf_dir = DATA_ROOT / "chexpert/hf/data"
    img_dir = DATA_ROOT / "chexpert/hf_preprocessed"
    df = pd.read_csv(csv_path)

    def _norm(p: str) -> str:
        name = re.sub(r"^preproc_224x224/", "", p).replace(".jpg.png", ".jpg")
        m = re.fullmatch(r"(patient\d+)_(study\d+)_(view\d+_.*\.jpg)", name)
        return f"CheXpert-v1.0-small/train/{m.group(1)}/{m.group(2)}/{m.group(3)}"

    df["hf_path"] = df["path_preproc"].astype(str).map(_norm)
    wanted = set(df["hf_path"])
    task_cols = [t for t, _ in TASKS_6]
    hf_parts = []
    for shard in sorted(hf_dir.glob("train-*.parquet")):
        part = pq.read_table(shard, columns=["Path", *task_cols]).to_pandas()
        part = part[part["Path"].isin(wanted)]
        if not part.empty:
            hf_parts.append(part)
    hf_df = pd.concat(hf_parts, ignore_index=True).drop_duplicates(subset=["Path"])
    merged = df.merge(hf_df, left_on="hf_path", right_on="Path", how="inner", suffixes=("_csv", ""))
    paths = [str(img_dir / p) for p in merged["path_preproc"].astype(str)]
    y = np.stack([(merged[t] == 3).to_numpy(dtype=np.int64) for t in task_cols], axis=1)
    return _load_images_parallel(paths, resize_to_224=False, num_workers=num_workers), torch.from_numpy(y), TASKS_6


def load_padchest_split(
    split: Literal["valid", "test"],
    num_workers: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[str, str]]]:
    """Load PadChest `valid` or `test` frontal tensors with identical preprocessing."""
    if split == "test":
        return load_target_tensors("padchest", num_workers=num_workers)

    stage_dir = DATA_ROOT / "padchest/input-stage/images-224"
    manifest = stage_dir / "padchest-stage-manifest.jsonl"
    pc_csv = DATA_ROOT / "padchest/metadata/PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv"
    m_rows = []
    with manifest.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("kind") == "item" and rec.get("split") == "valid":
                m_rows.append((rec["image_id"], rec["relative_path"]))
    mdf = pd.DataFrame(m_rows, columns=["ImageID", "relative_path"]).drop_duplicates("ImageID")
    pc_df = pd.read_csv(pc_csv, usecols=["ImageID", "Projection", "Labels"], low_memory=False)
    merged = mdf.merge(pc_df, on="ImageID", how="inner")
    merged = merged[merged["Projection"].isin({"PA", "AP", "AP_horizontal"})].copy().reset_index(drop=True)
    lbl_map = {
        "Atelectasis": {"atelectasis", "atelectasis basal", "laminar atelectasis", "lobar atelectasis", "round atelectasis", "segmental atelectasis", "total atelectasis"},
        "Cardiomegaly": {"cardiomegaly"},
        "Pleural Effusion": {"pleural effusion", "loculated pleural effusion", "loculated fissural effusion"},
        "Consolidation": {"consolidation"},
        "Pneumothorax": {"pneumothorax", "hydropneumothorax"},
        "Edema": {"pulmonary edema"},
    }
    parsed = []
    for raw in merged["Labels"].fillna("[]"):
        try:
            parsed.append({str(x).strip().lower() for x in ast.literal_eval(raw)})
        except (ValueError, SyntaxError):
            parsed.append(set())
    y = np.stack([[1 if (lbls & lbl_map[t]) else 0 for lbls in parsed] for t, _ in TASKS_6], axis=1).astype(np.int64)
    paths = [str(stage_dir / p) for p in merged["relative_path"]]
    return _load_images_parallel(paths, resize_to_224=False, num_workers=num_workers), torch.from_numpy(y), TASKS_6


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
    """Forward pass returning sigmoid probabilities, optionally calibrated by op_threshs."""
    if device.type == "tpu":
        with torch.autocast("tpu", dtype=torch.bfloat16):
            logits = model(x)[:, class_indices]
    else:
        logits = model(x)[:, class_indices]
    probs = torch.sigmoid(logits.float())
    if thresh is not None:
        probs = safe_op_norm(probs, thresh)
    return probs


def prepare_source_model(
    src: str,
    tasks: list[tuple[str, str]],
    device: torch.device,
) -> tuple[nn.Module, list[int], torch.Tensor | None]:
    """Load XRV DenseNet-121 source checkpoint on CPU with TPU BN fix and extract op_threshs."""
    base_cpu = xrv.models.DenseNet(weights=WEIGHTS[src], cache_dir=str(DEFAULT_WEIGHTS_CACHE))
    raw_thresh = base_cpu.op_threshs.detach().clone() if base_cpu.op_threshs is not None else None
    base_cpu.op_threshs = None
    base_cpu.apply_sigmoid = False
    pathologies = list(base_cpu.pathologies)
    class_indices = [pathologies.index(head) for _, head in tasks]
    install_tpu_batchnorm_stats_fix(base_cpu)
    thresh_dev = raw_thresh[class_indices].to(device) if raw_thresh is not None else None
    return base_cpu, class_indices, thresh_dev


def run_cowa(
    model: nn.Module,
    loader: DataLoader,
    class_indices: list[int],
    thresh: torch.Tensor | None,
    device: torch.device,
    lr: float,
    min_weight: float = 0.01,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Run CoWA adaptation and return (targets, raw_logits)."""
    adapter = CoWATorchTPU(model, class_indices, device, lr=lr, min_weight=min_weight, seed=seed)
    if thresh is not None:
        adapter._forward_probs = lambda x: forward_calibrated(model, x, class_indices, thresh, device)  # type: ignore[method-assign]
    y, scores, _ = adapter.adapt_and_evaluate(loader)
    return y, scores


def run_cotta(
    model: nn.Module,
    loader: DataLoader,
    class_indices: list[int],
    thresh: torch.Tensor | None,
    device: torch.device,
    lr: float,
    ema_momentum: float = 0.999,
    restoration_prob: float = 0.01,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Run CoTTA adaptation and return (targets, raw_logits)."""
    seed_everything(seed)
    init_state = {k: v.detach().clone() for k, v in model.named_parameters()}
    teacher = copy.deepcopy(model).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    params = _select_bn_params(model)
    optimizer = torch.optim.Adam(params, lr=lr)
    for x, _ in loader:
        x = x.to(device)
        model.train()
        probs = forward_calibrated(model, x, class_indices, thresh, device)
        loss = _binary_entropy(probs).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            for tp, sp in zip(teacher.parameters(), model.parameters()):
                tp.data.mul_(ema_momentum).add_(sp.data, alpha=1.0 - ema_momentum)
            if random.random() < restoration_prob:
                for name, param in model.named_parameters():
                    if name in init_state:
                        param.data.copy_(init_state[name])
    return _evaluate_logits(teacher, loader, class_indices, device)


def run_rotta(
    model: nn.Module,
    loader: DataLoader,
    class_indices: list[int],
    thresh: torch.Tensor | None,
    device: torch.device,
    lr: float,
    steps: int = 1,
    ema_momentum: float = 0.999,
    memory_size: int = 64,
    nu: float = 0.001,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Run RoTTA adaptation and return (targets, raw_logits)."""
    seed_everything(seed)
    teacher = copy.deepcopy(model).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    global_bn = {}
    for name, module in model.named_modules():
        if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
            global_bn[name] = {
                "mean": module.running_mean.clone(),
                "var": module.running_var.clone(),
            }

    params = _select_bn_params(model)
    optimizer = torch.optim.Adam(params, lr=lr)
    mem_images: list[torch.Tensor] = []
    mem_ages: list[int] = []
    time_step = 0

    for x_cpu, _ in loader:
        for i in range(x_cpu.size(0)):
            if len(mem_images) < memory_size:
                mem_images.append(x_cpu[i].clone())
                mem_ages.append(time_step)
            else:
                oldest = mem_ages.index(min(mem_ages))
                mem_images[oldest] = x_cpu[i].clone()
                mem_ages[oldest] = time_step
        time_step += 1

        with torch.no_grad():
            for name, module in model.named_modules():
                if name in global_bn:
                    global_bn[name]["mean"] = (1.0 - nu) * global_bn[name]["mean"] + nu * module.running_mean
                    global_bn[name]["var"] = (1.0 - nu) * global_bn[name]["var"] + nu * module.running_var
                    module.running_mean.copy_(global_bn[name]["mean"])
                    module.running_var.copy_(global_bn[name]["var"])

        model.train()
        for _ in range(steps):
            n_samp = min(len(mem_images), 16)
            idxs = random.sample(range(len(mem_images)), n_samp)
            mem_x = torch.stack([mem_images[i] for i in idxs]).to(device)

            teacher.eval()
            with torch.no_grad():
                t_probs = forward_calibrated(teacher, mem_x, class_indices, thresh, device).detach()
            s_probs = forward_calibrated(model, mem_x, class_indices, thresh, device).clamp(1e-7, 1.0 - 1e-7)
            loss = (-t_probs * torch.log(s_probs) - (1.0 - t_probs) * torch.log(1.0 - s_probs)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            for tp, sp in zip(teacher.parameters(), model.parameters()):
                tp.data.mul_(ema_momentum).add_(sp.data, alpha=1.0 - ema_momentum)
    return _evaluate_logits(teacher, loader, class_indices, device)


def run_tent(
    model: nn.Module,
    loader: DataLoader,
    class_indices: list[int],
    thresh: torch.Tensor | None,
    device: torch.device,
    lr: float,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Run TENT adaptation and return (targets, raw_logits)."""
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


def run_eata(
    model: nn.Module,
    loader: DataLoader,
    class_indices: list[int],
    thresh: torch.Tensor | None,
    device: torch.device,
    lr: float,
    fisher_alpha: float = 50.0,
    e_margin: float = 0.4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Run two-pass EATA adaptation and return (targets, raw_logits)."""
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
