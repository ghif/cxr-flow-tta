# cxr-flow-tta

**Cross-Domain Chest X-Ray Test-Time Adaptation & Rectified Flow SDEdit**

`cxr-flow-tta` is a research codebase for studying cross-domain generalization, test-time adaptation (TTA), and pixel-space Rectified Flow SDEdit across multi-center chest radiograph (CXR) cohorts.

---

## Key Capabilities

- **Cross-Domain CXR Benchmarking:** Standardized evaluation pipelines for `torchxrayvision` DenseNet-121 backbones across CheXpert, PadChest, NIH ChestX-ray14, MIMIC-CXR, CXR-RAIT, and X-Raydar.
- **Test-Time Adaptation Baselines:** Implementations and validation-tuned evaluation scripts for AdaBN, TENT, CoTTA, EATA, RoTTA, and CoWA.
- **Rectified Flow SDEdit (`Path B`):** FiLM-conditional 224×224 pixel-space `UNet2D` Rectified Flow trained on frontal PadChest radiographs, supporting 2–4 step SDEdit manifold projection, frequency-band anchoring, and pathology-preservation analysis.
- **TorchTPU-Ready:** Configured for `bfloat16` execution and `torch.compile(backend="tpu", dynamic=False)` on TorchTPU `v6e`.

---

## Repository Structure

```text
cxr-flow-tta/
├── flow_tta/                 # Core library package
│   ├── paths.py              # Centralized dataset, split, output, and cache paths
│   ├── data/                 # CXR & PadChest dataset loaders
│   ├── flow/                 # Rectified Flow loss, SDEdit projection, counterfactual editing
│   ├── models/               # FiLM-conditional UNet2D backbone
│   └── tta/                  # Test-time adaptation modules
├── scripts/                  # Training, TTA evaluation, and ablation entry points
├── tests/                    # Unit tests (e.g., UNet2D, Rectified Flow, bfloat16 checks)
├── docs/                     # Technical reports, experiment analyses, and paper drafts
├── datafiles/                # Dataset split CSVs (e.g., CheXpert sample splits)
├── cache/                    # Cached pretrained weights and preprocessed tensors
├── runs/                     # Experiment outputs, checkpoints, and comparison tables
└── environment-torchtpu.yml  # Conda environment specification
```

---

## Environment Setup

The project targets Python 3.13 with CPU PyTorch and TorchTPU (`torch==2.15.0+cpu`, `torch-tpu==0.2.0`), defined in [`environment-torchtpu.yml`](environment-torchtpu.yml).

```bash
# Create the environment from the spec
conda env create -f environment-torchtpu.yml
conda activate crl-cxr-torchtpu
```

If you are working on the shared workstation, you can also activate the pre-installed environment directly:

```bash
conda activate /mnt/data/miniconda/envs/crl-cxr
```

---

## Paths & Configuration

All dataset, split, output, and cache paths are centralized in [`flow_tta/paths.py`](flow_tta/paths.py) and can be overridden via environment variables so collaborators can run experiments without modifying code:

| Variable | Description | Default |
|---|---|---|
| `CXR_DATA_ROOT` | Root directory containing CXR datasets | `/mnt/data/dataset` |
| `CXR_SPLIT_DIR` | Directory containing train/val/test split CSVs | `<repo>/datafiles/chexpert` |
| `CXR_OUTPUT_ROOT` | Root directory for checkpoints, logs, and CSVs | `<repo>/runs` |
| `CXR_WEIGHTS_CACHE` | Cache directory for pretrained backbone weights | `<repo>/cache/weights_cache` |

---

## Quickstart

### Run Unit Tests

```bash
pytest tests/
```

### Train PadChest Rectified Flow

```bash
python scripts/train_padchest_flow.py
```

### Evaluate Rectified Flow & SDEdit

```bash
python scripts/evaluate_padchest_flow_report.py
```

### Run Cross-Domain TTA Baselines

```bash
# TENT, CoTTA, EATA, RoTTA
python scripts/evaluate_tta_baselines_cross_domain.py

# AdaBN and CoWA
python scripts/evaluate_adabn_cross_domain.py
python scripts/evaluate_cowa_cross_domain.py
```

---

## Reports & Documentation

Detailed empirical findings and methodology notes are maintained in [`docs/`](docs/):

- [PadChest Path B Rectified Flow: Algorithm, Training Dynamics, and Empirical Evaluation](docs/2026-11-28-padchest-rectified-flow-report.md)
- [2–4 Step Rectified Flow / Consistency SDEdit with Pathology Preservation](docs/2026-11-26-rectified-flow-sdedit-pathology-preservation.md)
- [Cross-Domain DenseNet-121 Benchmark Report](docs/torchxrayvision-densenet121-cross-domain-report.md)
- [CXR-RAIT Cross-Domain Report](docs/2026-11-14-cxr-rait-xdomain-report.md)

---

## Collaborating & Contributing

We welcome contributions! To keep experiments reproducible and the codebase clean:

1. **Use centralized paths:** Import `DATA_ROOT`, `SPLIT_DIR`, `OUTPUT_ROOT`, and `WEIGHTS_CACHE` from `flow_tta.paths` rather than hardcoding local paths.
2. **Keep library code modular:** Place reusable data loaders, models, flow utilities, and TTA methods under `flow_tta/`, and keep CLI/experiment orchestration in `scripts/`.
3. **Add tests for new components:** Add unit tests under `tests/` (especially verifying shapes and `bfloat16` compatibility for TorchTPU) and run `pytest tests/` before opening a pull request.
4. **Document major experiments:** Summarize new benchmark results, ablations, and visual audits in `docs/` with links to the corresponding scripts and `runs/` artifacts.
