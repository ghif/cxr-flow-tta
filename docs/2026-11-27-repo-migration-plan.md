# Repository Migration Plan: Cross-Domain CXR TTA & Rectified Flow (`cxr-flow-tta`)

**Date:** 27 November 2026  
**Source Repository:** `CRL-for-CXR-Classification`  
**Target Repository:** `cxr-flow-tta` (or `pathology-preserving-flow-tta`)

---

## 1. Goal & Rationale

Separate the **Cross-Domain CXR Test-Time Adaptation & Rectified Flow SDEdit** research line from `CRL-for-CXR-Classification` (which is scoped to Causal Representation Learning: `race_invariance`, `view_invariance`, and CheXpert Table 1).

Key benefits of migrating:
- **Environment isolation:** Uses the TorchTPU environment (`environment-torchtpu.yml`, Python 3.13, `torch-tpu==0.2.0`) rather than the CRL Poetry lockfile (`torch==2.4.1`, `lightning==2.4.0`).
- **Clean code organization:** Separates 15+ cross-domain XRV/TTA evaluation scripts and MICCAI/flow-matching drafts from unrelated CRL training launchers.
- **Zero dataset duplication:** Keeps large datasets under `/mnt/data/dataset/` untouched and referenced via configuration/symlinks.

---

## 2. Target Repository Layout

```text
cxr-flow-tta/
├── README.md
├── .gitignore
├── environment-torchtpu.yml
├── flow_tta/                         # Reusable library code (new + refactored)
│   ├── __init__.py
│   ├── data/                         # Dataset loaders & CheXpert split helpers
│   ├── models/                       # Frozen XRV wrappers, U-Net flow backbone
│   ├── flow/                         # Rectified Flow training, Reflow, SDEdit, Layers 1-3
│   └── tta/                          # AdaBN, TENT, EATA, CoTTA, RoTTA, CoWA, Modes A/B/C
├── scripts/                          # CLI evaluation, tuning, and ablation runners
├── datafiles/
│   └── chexpert/                     # Split CSVs (local/untracked if restricted)
└── docs/                             # Cross-domain reports, paper drafts, proposals
```

---

## 3. File-by-File Inventory

### 3.1 Migrate (Copy & Refactor)

| Source Path (`CRL-for-CXR-Classification`) | Target Path (`cxr-flow-tta`) | Notes |
|---|---|---|
| `environment-torchtpu.yml` | `environment-torchtpu.yml` | Consider renaming env from `crl-cxr-torchtpu` to `cxr-flow-tta` if creating a fresh conda env. |
| `scripts/tta_common.py` | `flow_tta/tta_common.py` (or `scripts/tta_common.py`) | Refactor `REPO / "datafiles/..."` and `/mnt/data/dataset/...` into configurable env vars (`CXR_DATA_ROOT`, `CXR_SPLIT_DIR`). |
| `scripts/tune_tta_on_val.py` | `scripts/tune_tta_on_val.py` | Update imports if `tta_common` moves into `flow_tta/`. |
| `scripts/ablate_tta_tuned.py` | `scripts/ablate_tta_tuned.py` | Keep tuned hyperparameter ablations reproducible. |
| `scripts/evaluate_tta_baselines_cross_domain.py` | `scripts/evaluate_tta_baselines_cross_domain.py` | Core 24-pair TTA baseline benchmark (`TENT`, `EATA`, `CoTTA`, `RoTTA`). |
| `scripts/evaluate_tta_tuned_cross_domain.py` | `scripts/evaluate_tta_tuned_cross_domain.py` | Tuned TTA cross-domain evaluation. |
| `scripts/evaluate_cowa_cross_domain.py` | `scripts/evaluate_cowa_cross_domain.py` | `CoWA` cross-domain evaluator. |
| `scripts/evaluate_adabn_cross_domain.py` | `scripts/evaluate_adabn_cross_domain.py` | `AdaBN` cross-domain evaluator. |
| `scripts/evaluate_torchxrayvision_chexpert.py` | `scripts/evaluate_torchxrayvision_chexpert.py` | **Dependency note:** imports `prediction.datasets.cxr.CXRDataset` — inline or port `CXRDataset` into `flow_tta/data/` to drop `prediction/` dependency. |
| `scripts/evaluate_torchxrayvision_chexpert_padchest.py` | `scripts/evaluate_torchxrayvision_chexpert_padchest.py` | PadChest / CheXpert XRV evaluator. |
| `scripts/evaluate_torchxrayvision_mimic.py` | `scripts/evaluate_torchxrayvision_mimic.py` | MIMIC-CXR XRV evaluator. |
| `scripts/evaluate_torchxrayvision_nih.py` | `scripts/evaluate_torchxrayvision_nih.py` | NIH ChestX-ray14 XRV evaluator. |
| `scripts/evaluate_torchxrayvision_rait.py` | `scripts/evaluate_torchxrayvision_rait.py` | CXR-RAIT XRV evaluator. |
| `scripts/evaluate_torchxrayvision_rait_5pathologies.py` | `scripts/evaluate_torchxrayvision_rait_5pathologies.py` | CXR-RAIT 5-pathology evaluator. |
| `scripts/evaluate_torchxrayvision_xraydar.py` | `scripts/evaluate_torchxrayvision_xraydar.py` | X-Raydar evaluator (needed for bbox preservation audit). |
| `docs/torchxrayvision-densenet121-cross-domain-report.md` | `docs/torchxrayvision-densenet121-cross-domain-report.md` | Primary empirical motivation report. |
| `docs/2026-11-17-miccai2027-dcc-sfda-paper-draft.md` | `docs/2026-11-17-miccai2027-dcc-sfda-paper-draft.md` | Related SFDA paper draft. |
| `docs/2026-11-26-rectified-flow-sdedit-pathology-preservation.md` | `docs/2026-11-26-rectified-flow-sdedit-pathology-preservation.md` | Core Rectified Flow SDEdit proposal & literature review. |
| `docs/2026-11-14-cxr-rait-xdomain-report.md` | `docs/2026-11-14-cxr-rait-xdomain-report.md` | Supporting CXR-RAIT cross-domain report. |
| `docs/torchxrayvision-densenet121-cxr-rait-cross-domain-report.md` | `docs/torchxrayvision-densenet121-cxr-rait-cross-domain-report.md` | Supporting XRV CXR-RAIT report. |

### 3.2 Leave Behind in `CRL-for-CXR-Classification`

- `prediction/` (`race_invariance.py`, `view_invariance.py`, `chexpert_table1.py`, `mcc.py`, `backbones.py`) — except for porting `CXRDataset` if needed by `evaluate_torchxrayvision_chexpert.py`.
- `chexpert/` (`prepare_hf_baseline.py`, `run_resnet18_baseline.py`, HF runs).
- `scripts/run_chexpert_table1.py`, `scripts/evaluate_resnet18_rait.py`, and CRL `.sh` launchers (`race_invariance_more.sh`, `view_invariance*.sh`, `train_job_*.sh`, `test.sh`).
- `pyproject.toml` and `poetry.lock`.
- CRL docs (`replication-guide.md`, `chexpert-table1-training-plan.md`, `resnet18-chexpert-*.md`).

---

## 4. Step-by-Step Execution Plan

### Step 1: Initialize `cxr-flow-tta`
1. Create the new directory/repository alongside `CRL-for-CXR-Classification` (e.g., `/mnt/data/cxr-flow-tta`) and initialize Git with a `.gitignore` excluding `.env`, checkpoints (`*.pt`, `*.pth`, `*.ckpt`), `datafiles/`, `runs/`, and `outputs/`.
2. Copy `environment-torchtpu.yml` and verify the existing `crl-cxr-torchtpu` conda environment works inside the new repo (no need to rebuild TorchTPU unless renaming the env).

### Step 2: Copy & Decouple Scripts
1. Copy the scripts and docs listed in Section 3.1 into `cxr-flow-tta`.
2. Port `CXRDataset` from `prediction/datasets/cxr.py` into `flow_tta/data/cxr.py` (or update `scripts/evaluate_torchxrayvision_chexpert.py`) so there are zero imports from `prediction.*`.
3. Centralize dataset & split paths in `scripts/tta_common.py` (e.g., `CXR_DATASET_ROOT=/mnt/data/dataset` and `CXR_SPLIT_DIR`), and symlink or copy `datafiles/chexpert/chexpert.sample.{train,val,test}.csv` locally without committing restricted metadata.

### Step 3: Smoke-Test Parity on TorchTPU
Run one lightweight verification command in `cxr-flow-tta` before writing new Rectified Flow code:
1. CLI `--help` check on `scripts/evaluate_tta_baselines_cross_domain.py` and `scripts/evaluate_tta_tuned_cross_domain.py`.
2. Small-batch or cached parity check on `padchest → nih` (`No Adapt.` AUROC `0.7126`) to confirm identical preprocessing, splits, and TorchTPU `bfloat16` throughput.

### Step 4: Clean Up `CRL-for-CXR-Classification` (Optional)
Once `cxr-flow-tta` passes parity checks:
- Keep `CRL-for-CXR-Classification` clean on its CRL baseline state (avoid adding new Rectified Flow code here).
- Optionally remove or archive the untracked/new TTA scripts from `CRL-for-CXR-Classification` if they were not meant to live there permanently.

---

## 5. First Milestones in the New Repo
1. **PadChest Rectified Flow Training:** Implement `224×224` pixel-space U-Net flow matching (`flow_tta/models/`, `flow_tta/flow/`) trained exclusively on PadChest frontal `train` split.
2. **Baseline Comparison:** Benchmark **Mode A (`Source-Proj`)** ($K \in \{2, 3, 4\}$, $t_0 \in \{0.65, 0.75, 0.85\}$) against `No Adapt.`, `DDA` (multi-step + ILVR), and classical histogram matching on `padchest → nih`.
3. **Pathology Preservation Audit:** Measure X-Raydar bounding-box preservation ratio and rare-class AUROC (`Pneumothorax`, `Atelectasis`) across Layers 1–3.
