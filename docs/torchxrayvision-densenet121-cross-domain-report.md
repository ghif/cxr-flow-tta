# Cross-Domain Chest X-Ray Classification and Test-Time Adaptation with Pretrained DenseNet-121

## Abstract

We present a systematic cross-domain evaluation of four pretrained TorchXRayVision DenseNet-121 classifiers—trained on **CheXpert**, **PadChest**, **MIMIC-CXR**, and **NIH ChestX-ray14**—across **six target cohorts** (**CheXpert**, **PadChest**, **CXR-RAIT**, **MIMIC-CXR**, **X-Raydar**, and **NIH ChestX-ray14**, totaling **63,791** test radiographs) on **TorchTPU**. Across all **24 source–target pairs** (20 cross-domain and 4 in-domain reference baselines), we benchmark **unadapted zero-shot transfer (`No Adapt.`)** against **six source-free test-time adaptation (TTA) algorithms**: **AdaBN**, **TENT**, **CoTTA**, **EATA**, **RoTTA**, and **CoWA**.

Our experiments reveal four main findings:
1. **PadChest generalizes best across external domains:** Without adaptation, `densenet121-res224-pc` achieves the highest cross-domain macro AUROC on **NIH ChestX-ray14** (`0.7126`, exceeding even the in-domain NIH model at `0.7025`), **X-Raydar** (`0.7527`), and **CXR-RAIT** (`0.7000`).
2. **Exact alignment with published benchmarks:** On the official NIH `test_list.txt` split, our `CheXpert → NIH` unadapted (`0.6457`) and AdaBN (`0.6685`) baselines match Table 1 of Jeong et al. (MICCAI 2026: `64.6` and `67.0`) to within `0.0015`.
3. **Stability vs. collapse across TTA families:** Across the 20 cross-domain pairs, **No Adapt.** (`0.6941 ± 0.0457`), **CoTTA** (`0.6921 ± 0.0466`), **AdaBN** (`0.6914 ± 0.0472`), and **RoTTA** (`0.6905 ± 0.0476`) remain stable at default settings. Pure or weakly regularized entropy-minimization methods collapse on long streams (`174–400` batches) at uncalibrated `lr = 1e-3` (**TENT** `0.6308`, **EATA** `0.6350`, **CoWA** `0.6266`), but **all five gradient-based TTA methods improve under leak-free validation-tuned hyperparameters** (**CoTTA** `0.6940 ± 0.0471`, **RoTTA** `0.6940 ± 0.0458`, **TENT** `0.6922 ± 0.0511`, **CoWA** `0.6918 ± 0.0483`, **EATA** `0.6908 ± 0.0506`, each winning `10–12` of 20 cross-domain pairs over `No Adapt.`).
4. **Runtime–accuracy trade-off:** Offline TTA adds **~3× to ~29×** wall-clock overhead over compiled `No Adapt.` inference, with **EATA** being the slowest (~6× slower than TENT) due to its two-pass Fisher estimation.

---

## 1. Experimental Setup

### 1.1 Source Models and Shared Pathology Space

All source models are `torchxrayvision==1.5.7` DenseNet-121 backbones (`op_threshs = None`, `apply_sigmoid = False` for TorchTPU compatibility):

| Source Key | TorchXRayVision Weights | Checkpoint SHA-256 |
| --- | --- | --- |
| `chexpert` | `densenet121-res224-chex` | `1a914ae802170187a4852e594708206c12468eeeefd66aa4e8e26141649d61a4` |
| `padchest` | `densenet121-res224-pc` | `a9148ef62ae4e7a31a9bed8cef22811f39681cd61e4390398936efc6280af521` |
| `mimic_ch` | `densenet121-res224-mimic_ch` | `23b13a04459684ffa41247d068207a7657b4e1b4dec2b02431f5026bd75b1189` |
| `nih` | `densenet121-res224-nih` | `31a5475c6b1383a7edbfcaf96af9ce302eb9969cfe28b6b8b5859afc6f274fdf` |

We evaluate **6 shared thoracic pathologies**: `Atelectasis`, `Cardiomegaly`, `Pleural Effusion` (`Effusion` head), `Consolidation`, `Pneumothorax`, and `Edema`. On **CXR-RAIT** and **X-Raydar**, `Edema` is omitted because no direct `edema` label exists in their annotation schemas; we therefore report both **5-pathology** (common to all 6 targets) and **all-available-pathology** macro averages.

### 1.2 Target Cohorts and Preprocessing

| Target Cohort | N | Batches (`B=64`) | Label Source & Binarization | Image Format & Normalization |
| --- | ---: | ---: | --- | --- |
| **CheXpert** | 21,438 | 335 | `chexpert.sample.test.csv` joined with HF `danjacobellis/chexpert` Parquet shards; U-Zeroes (`code == 3` → `1`) | 224×224 `uint8` PNG, `normalize(maxval=255)` |
| **PadChest** | 11,111 | 174 | `padchest-stage-manifest.jsonl` (`split == "test"`, frontal `PA`/`AP`/`AP_horizontal`) + `PADCHEST_..._160K_01.02.19.csv` | 224×224 **`uint16`** PNG, `normalize(maxval=65535)` |
| **CXR-RAIT** | 3,248 | 51 | `labels_5pathologies.csv` (`prediction_nlp >= 0.5` from `all_years_rekonsiliasi_final.csv`); 5 pathologies | 224×224 `uint8` PNG, `normalize(maxval=255)` |
| **MIMIC-CXR** | 1,419 | 23 | Frontal `AP`/`PA` from Kaggle `simhadrisadaram/mimic-cxr-dataset` (`mimic_cxr_aug_validate.csv`), negation-aware regex over `text` | 512×512 RGB JPEG → grayscale, `normalize(255)`, `XRayResizer(224)` |
| **X-Raydar** | 979 | 16 | `annotations.jsonl` radiologist-adjudicated `consensus_labels`; 5 pathologies | Full-res `uint8` PNG → `normalize(255)`, `XRayResizer(224)` |
| **NIH ChestX-ray14** | 25,596 | 400 | Official `test_list.txt` + `Data_Entry_2017.csv` from Kaggle `nih-chest-xrays/data`, pipe-delimited `Finding Labels` | 1024×1024 `uint8` PNG → `normalize(255)`, `XRayResizer(224)` |

### 1.3 Hardware, Environment, and TTA Protocols

All runs executed on **TorchTPU** (`/mnt/data/miniconda/envs/crl-cxr`, Python 3.13, `torch-tpu==0.2.0`, `bfloat16` autocast, `batch_size = 64`, `seed = 42`). Because TorchTPU cannot trace `op_threshs` (`aten.index_put`), probabilities during adaptation are computed via `torch.sigmoid(raw_logits)`. All gradient-based methods adapt only BatchNorm affine parameters (`weight`, `bias`) using Adam (`lr = 1e-3`, `steps = 1`), with `install_tpu_batchnorm_stats_fix` attached so `train()`-mode BatchNorm EMA updates are preserved:

- **AdaBN** (Li et al., ICLR-W 2017): Resets BN running stats (`momentum = None`) and accumulates cumulative target-domain mean/variance in `train()` mode (`no_grad`).
- **TENT** (Wang et al., ICLR 2021): Minimizes unweighted binary entropy $H(\hat{y})$.
- **CoTTA** (Wang et al., CVPR 2022): Student entropy minimization + teacher EMA (`0.999`) + stochastic restoration (`0.01`).
- **EATA** (Niu et al., ICML 2022): Two-pass adaptation—Pass 0 estimates diagonal Fisher information; Pass 1 minimizes entropy on low-entropy samples (`ent / log 2 < 0.4`) with Fisher regularization (`alpha = 50.0`).
- **RoTTA** (Yuan et al., CVPR 2023): Memory bank (`size = 64`, sample `16`) + robust BN EMA (`nu = 0.001`) + teacher–student cross-entropy (`ema = 0.999`).
- **CoWA** (Jeong et al., MICCAI 2026): Accumulates target pathology co-occurrence matrix (`threshold = 0.5`) and weights per-sample entropy by Frobenius consistency (`tau = 0.1`, `min_weight = 0.01`).

---

## 2. Main Results: Unadapted vs. Six TTA Methods (All 24 Pairs)

Table 1 reports **Macro AUROC** across all available pathologies per target (6 pathologies on CheXpert, PadChest, MIMIC-CXR, NIH; 5 pathologies on CXR-RAIT, X-Raydar). For all five gradient-based TTA methods (`TENT`, `CoTTA`, `EATA`, `RoTTA`, `CoWA`), Table 1 reports the **leak-free validation-tuned** configurations (`TENT` `lr=5e-5, op_norm`; `CoTTA` `lr=1e-3, op_norm`; `EATA` `lr=5e-5, fa=500, op_norm`; `RoTTA` `lr=5e-5, uncal`; `CoWA` `lr=2e-5, op_norm`); `AdaBN` is gradient-free with no tunable adaptation hyperparameters. **Bold** marks the best method per row (including ties).

| Source → Target | Regime | N | `No Adapt.` | `AdaBN` | `TENT` *(tuned)* | `CoTTA` *(tuned)* | `EATA` *(tuned)* | `RoTTA` *(tuned)* | `CoWA` *(tuned)* |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `chexpert → chexpert` | In-domain | 21,438 | **0.7173** | 0.7106 | 0.7119 | 0.7139 | 0.7111 | **0.7173** | 0.7134 |
| `padchest → chexpert` | Cross-domain | 21,438 | 0.6858 | 0.6940 | 0.6920 | 0.6840 | 0.6928 | 0.6846 | **0.6952** |
| `mimic_ch → chexpert` | Cross-domain | 21,438 | 0.6665 | 0.6442 | 0.6409 | 0.6602 | 0.6452 | **0.6667** | 0.6452 |
| `nih → chexpert` | Cross-domain | 21,438 | 0.6503 | 0.6674 | 0.6666 | 0.6566 | **0.6699** | 0.6498 | 0.6666 |
| `chexpert → padchest` | Cross-domain | 11,111 | 0.7747 | 0.7732 | 0.7744 | 0.7749 | **0.7756** | 0.7747 | 0.7754 |
| `padchest → padchest` | In-domain | 11,111 | 0.8636 | 0.8644 | 0.8650 | 0.8634 | **0.8653** | 0.8638 | 0.8630 |
| `mimic_ch → padchest` | Cross-domain | 11,111 | 0.7738 | 0.7778 | **0.7866** | 0.7794 | 0.7803 | 0.7737 | 0.7733 |
| `nih → padchest` | Cross-domain | 11,111 | 0.7832 | 0.7840 | **0.7894** | 0.7879 | 0.7878 | 0.7834 | 0.7813 |
| `chexpert → cxr_rait` | Cross-domain | 3,248 | 0.6806 | 0.6644 | 0.6678 | **0.6807** | 0.6675 | 0.6806 | 0.6682 |
| `padchest → cxr_rait` | Cross-domain | 3,248 | 0.7000 | 0.7037 | 0.7037 | 0.7000 | **0.7043** | 0.7001 | 0.7032 |
| `mimic_ch → cxr_rait` | Cross-domain | 3,248 | **0.6459** | 0.6181 | 0.6244 | 0.6458 | 0.6230 | 0.6458 | 0.6227 |
| `nih → cxr_rait` | Cross-domain | 3,248 | 0.6613 | **0.6835** | 0.6833 | 0.6621 | 0.6834 | 0.6612 | 0.6821 |
| `chexpert → mimic_cxr` | Cross-domain | 1,419 | **0.7138** | 0.7104 | 0.7116 | **0.7138** | 0.7103 | **0.7138** | 0.7115 |
| `padchest → mimic_cxr` | Cross-domain | 1,419 | 0.7111 | 0.7045 | 0.7077 | 0.7111 | 0.7058 | **0.7112** | 0.7076 |
| `mimic_ch → mimic_cxr` | In-domain | 1,419 | **0.7122** | 0.6894 | 0.6926 | 0.7121 | 0.6903 | **0.7122** | 0.6928 |
| `nih → mimic_cxr` | Cross-domain | 1,419 | 0.6762 | 0.6798 | 0.6797 | 0.6764 | **0.6799** | 0.6762 | 0.6791 |
| `chexpert → xraydar` | Cross-domain | 979 | 0.6727 | 0.6853 | **0.6945** | 0.6728 | 0.6942 | 0.6727 | 0.6944 |
| `padchest → xraydar` | Cross-domain | 979 | **0.7527** | 0.7328 | 0.7465 | **0.7527** | 0.7415 | **0.7527** | 0.7465 |
| `mimic_ch → xraydar` | Cross-domain | 979 | 0.6592 | 0.6334 | **0.6610** | 0.6594 | 0.6544 | 0.6592 | 0.6605 |
| `nih → xraydar` | Cross-domain | 979 | 0.6815 | 0.6846 | **0.6880** | 0.6815 | 0.6847 | 0.6815 | 0.6875 |
| `chexpert → nih` | Cross-domain | 25,596 | 0.6457 | **0.6685** | 0.6632 | 0.6410 | 0.6634 | 0.6451 | 0.6644 |
| `padchest → nih` | Cross-domain | 25,596 | 0.7126 | 0.6914 | 0.6703 | 0.7100 | 0.6589 | **0.7128** | 0.6701 |
| `mimic_ch → nih` | Cross-domain | 25,596 | **0.6346** | 0.6277 | 0.5931 | 0.6303 | 0.5924 | 0.6343 | 0.6005 |
| `nih → nih` | In-domain | 25,596 | **0.7025** | 0.6987 | 0.6776 | 0.6992 | 0.6720 | **0.7025** | 0.6775 |

### Aggregate Summary Across the 20 Cross-Domain Pairs

| Method | Mean AUROC | Std | Min | Max | Pairs Won (of 24) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `No Adapt.` | **0.6941** | 0.0457 | **0.6346** | 0.7832 | 7 |
| `CoTTA` *(val-tuned)* | 0.6940 | 0.0471 | 0.6303 | 0.7879 | 3 |
| `RoTTA` *(val-tuned)* | 0.6940 | 0.0458 | 0.6343 | 0.7834 | **8** |
| `TENT` *(val-tuned)* | 0.6922 | 0.0511 | 0.5931 | **0.7894** | 5 |
| `CoWA` *(val-tuned)* | 0.6918 | 0.0483 | 0.6005 | 0.7813 | 1 |
| `AdaBN` | 0.6914 | 0.0472 | 0.6181 | 0.7840 | 2 |
| `EATA` *(val-tuned)* | 0.6908 | 0.0506 | 0.5924 | 0.7878 | 5 |
| `CoTTA` *(default `1e-3`, uncal)* | 0.6921 | 0.0466 | 0.6291 | 0.7793 | — |
| `RoTTA` *(default `1e-3`, uncal)* | 0.6905 | 0.0476 | 0.6247 | 0.7820 | — |
| `EATA` *(default `1e-3`, uncal)* | 0.6350 | 0.0634 | 0.5362 | 0.7702 | — |
| `TENT` *(default `1e-3`, uncal)* | 0.6308 | 0.0659 | 0.5372 | 0.7551 | — |
| `CoWA` *(default `1e-3`, uncal)* | 0.6266 | 0.0555 | 0.5404 | 0.7345 | — |

### 2.1 Insights and Interpretation

1. **Leak-free tuning eliminates collapse, yet `No Adapt.` remains unbeaten in aggregate:**
   Lowering learning rates and restoring `op_norm` calibration recovers `+0.0558` to `+0.0652` macro AUROC over default `1e-3` for `TENT`, `CoWA`, and `EATA`, and lifts `CoTTA` (`0.6921 → 0.6940`) and `RoTTA` (`0.6905 → 0.6940`). Even so, `No Adapt.` (`0.6941 ± 0.0457`) retains the highest 20-pair cross-domain mean AUROC and highest worst-case floor (`0.6346`), with every tuned TTA method averaging `-0.0001` to `-0.0033` below it.
2. **Two opposing regimes—high-variance BN/entropy adaptation vs. conservative teacher-EMA:**
   - **Aggressive BN/entropy methods (`TENT`, `CoWA`, `EATA`, `AdaBN`)** capture large gains when source–target covariate or calibration mismatch is strong (e.g., `chexpert → nih`: `0.6457 → 0.6632–0.6685`; `nih → chexpert`: `0.6503 → 0.6666–0.6699`; `chexpert → xraydar`: `0.6727 → 0.6942–0.6945`). However, they incur sharp drops when source representations already generalize well or target label priors differ (e.g., `padchest → nih`: `0.7126 → 0.6589–0.6703` for gradient methods and `0.6914` for `AdaBN`; `mimic_ch → nih`: `0.6346 → 0.5924–0.6005`; `mimic_ch → chexpert`: `0.6665 → 0.6409–0.6452`), as well as slight regressions on in-domain cohorts (`chexpert → chexpert`, `mimic_ch → mimic_cxr`, `nih → nih`).
   - **Conservative methods (`RoTTA` at `lr=5e-5, uncal`; `CoTTA` at `lr=1e-3, op_norm`)** stay tightly anchored to `No Adapt.` (`0.6940` mean AUROC). `RoTTA` wins `8 / 24` rows and avoids `padchest → nih` degradation (`0.7128` vs. `0.7126`), but its small effective updates also forego the `+0.016` to `+0.020` gains on `chexpert → nih` (`0.6451`) and `nih → chexpert` (`0.6498`).
3. **Why PadChest is the strongest unadapted source:**
   Across unseen targets, `padchest` (`densenet121-res224-pc`) achieves the highest `No Adapt.` AUROC on **NIH** (`0.7126`, exceeding in-domain `nih → nih` at `0.7025`), **X-Raydar** (`0.7527`), and **CXR-RAIT** (`0.7000`), reflecting broader acquisition diversity in its 160k-image training distribution.
4. **Implication for multi-label CXR TTA:**
   Off-the-shelf unsupervised entropy minimization assumes balanced, mutually exclusive predictions and can push confident representations toward target prior biases on heavily imbalanced multi-label CXR cohorts. Reliably beating `No Adapt.` across all pairs requires **selective/gated adaptation** (preserving source BN stats on well-aligned pairs like `padchest → nih`) or **prevalence-aware multi-label objectives**.

---

## 3. Runtime and Computational Complexity

### 3.1 Asymptotic Complexity

Let $N$ be the target cohort size, $B$ the batch size, $T = \lceil N/B \rceil$ the number of batches, $L$ the number of BatchNorm layers ($L = 121$ in DenseNet-121), $P_{\text{BN}}$ the trainable BN affine parameters, $C$ the number of pathologies, and $C_{\text{fwd}}, C_{\text{bwd}}$ the cost of one forward and backward pass per batch:

| Method | Passes over Target Data | Complexity per Cohort | Gradient Updates? |
| --- | --- | --- | :---: |
| `No Adapt.` | 1 (`eval`) | $O(T \cdot C_{\text{fwd}})$ | No |
| `AdaBN` | 2 (1 `train` no-grad + 1 `eval`) | $O(2 T \cdot C_{\text{fwd}} + T \cdot L)$ | No |
| `TENT` | 2 (1 `train` fwd/bwd + 1 `eval`) | $O(T(C_{\text{fwd}} + C_{\text{bwd}}) + T \cdot C_{\text{fwd}})$ | Yes |
| `CoTTA` | 2 (1 `train` fwd/bwd + 1 `eval`) | $O(T(C_{\text{fwd}} + C_{\text{bwd}} + P) + T \cdot C_{\text{fwd}})$ | Yes |
| `RoTTA` | 2 (1 memory-bank teacher+student + 1 `eval`) | $O(T(C_{\text{fwd}}^{\text{mem}} + C_{\text{bwd}}^{\text{mem}} + P + L) + T \cdot C_{\text{fwd}})$ | Yes |
| `CoWA` | 2 (dual `eval`+`train` in Pass 1 + 1 `eval`) | $O(T(2 C_{\text{fwd}} + C_{\text{bwd}} + B C^2) + T \cdot C_{\text{fwd}})$ | Yes |
| `EATA` | **3** (1 Fisher fwd/bwd + 1 adapt fwd/bwd + 1 `eval`) | $O(2 T(C_{\text{fwd}} + C_{\text{bwd}} + P_{\text{BN}}) + T \cdot C_{\text{fwd}})$ | Yes |

### 3.2 Observed Median Wall-Clock Adaptation Time (TorchTPU, `batch_size = 64`)

Table 2 reports the **median adaptation-only wall-clock time** (in seconds, excluding Pass 2 evaluation and initial XLA compilation outliers) across the 4 source models for each target cohort, alongside compiled `No Adapt.` inference time where measured:

| Target Cohort | N | `No Adapt.` *(compiled)* | `TENT` | `CoTTA` | `RoTTA` | `AdaBN` | `CoWA` | `EATA` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **X-Raydar** | 979 | — | 1.41s | 1.72s | 2.14s | 3.37s | 3.76s | 11.38s |
| **MIMIC-CXR** | 1,419 | 3.80s | 2.02s | 2.38s | 2.85s | 4.80s | 5.23s | 15.88s |
| **CXR-RAIT** | 3,248 | 1.14s | 4.62s | 5.45s | 6.57s | 10.56s | 11.93s | 33.32s |
| **PadChest** | 11,111 | 5.03s | 15.58s | 18.25s | 21.51s | 36.27s | 40.57s | 101.35s |
| **CheXpert** | 21,438 | 7.47s | 28.91s | 32.54s | 42.95s | 73.48s | 74.80s | 191.13s |
| **NIH** | 25,596 | — | 37.06s | 43.11s | 48.85s | 86.12s | 93.38s | 230.58s |

Runtime scales linearly with $N$. In eager TorchTPU, **TENT** is the fastest TTA method (~3–4× slower than compiled `No Adapt.`), **CoTTA** and **RoTTA** add ~15–45% overhead for teacher EMA / memory sampling, **AdaBN** and **CoWA** take ~2.4–2.6× TENT (Python BN-EMA pre-hook over 121 layers / dual forward passes), and **EATA** is ~6.2× slower than TENT due to its full-dataset Fisher estimation pass.

### 3.3 Runtime–Accuracy Trade-off Interpretation

1. **Compute overhead without aggregate accuracy gain:**
   All seven TTA variants require at least 2 passes (or 3 for `EATA`) in eager mode, adding **3× to 29×** wall-clock latency over compiled `No Adapt.` inference (e.g., on CheXpert `N = 21,438`: `7.47s` compiled `No Adapt.` vs. `28.91s` `TENT`, `32.54s` `CoTTA`, `42.95s` `RoTTA`, `74.80s` `CoWA`, and `191.13s` `EATA`), while achieving `≤ 0.6941` mean cross-domain AUROC.
2. **Pareto frontier among TTA methods:**
   - **`TENT` (tuned)** offers the best **speed-to-gain ratio** when adaptation is beneficial (`28.91s` on CheXpert, `37.06s` on NIH; `0.6922` mean AUROC).
   - **`CoTTA` (tuned)** and **`RoTTA` (tuned)** sit at the **stability frontier** (`0.6940` mean AUROC) for only `~13–49%` more time than `TENT`.
   - **`EATA` (`191–231s`) and `CoWA` (`75–93s`)** are **Pareto-dominated on TorchTPU**: `EATA`'s two-pass Fisher estimation costs `~6×` `TENT` without improving mean AUROC (`0.6908` vs. `0.6922`), and `CoWA`'s dual forward pass + Python co-occurrence tracking costs `~2.5×` `TENT` for essentially identical accuracy (`0.6918` vs. `0.6922`).
   - **`AdaBN`** is slower than `TENT` (`73.48s` vs. `28.91s` on CheXpert) despite being gradient-free because the Python `forward_pre_hook` (`install_tpu_batchnorm_stats_fix`) runs across all 121 BatchNorm layers per batch on the host.

---

## 4. Per-Pathology Breakdown (`No Adapt.` Baseline) and Cohort Prevalence

### 4.1 Per-Pathology AUROC (`No Adapt.`)

| Pathology | CheX → PadChest | PadChest → CheX | CheX → RAIT | PadChest → RAIT | CheX → MIMIC | PadChest → MIMIC | CheX → X-Raydar | PadChest → X-Raydar | MIMIC → X-Raydar | CheX → NIH | PadChest → NIH | MIMIC → NIH | CheX → CheX (ref) | PadChest → PadChest (ref) | MIMIC → MIMIC (ref) | NIH → NIH (ref) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Atelectasis | 0.7013 | 0.5966 | 0.6183 | 0.6528 | 0.6685 | 0.6808 | 0.4645 | 0.5217 | 0.4793 | 0.5659 | 0.6549 | 0.6018 | 0.5811 | 0.7687 | 0.6912 | 0.6620 |
| Cardiomegaly | 0.8018 | 0.7142 | 0.7952 | 0.8809 | 0.7512 | 0.7511 | 0.7332 | 0.8938 | 0.7391 | 0.6229 | 0.7959 | 0.6008 | 0.7264 | 0.8952 | 0.7177 | 0.8079 |
| Pleural Effusion | 0.8941 | 0.8080 | 0.7591 | 0.8027 | 0.8093 | 0.8014 | 0.7477 | 0.8146 | 0.7406 | 0.6731 | 0.7517 | 0.6972 | 0.8375 | 0.9405 | 0.8023 | 0.7466 |
| Consolidation | 0.7551 | 0.6559 | 0.5457 | 0.5482 | 0.6657 | 0.6576 | 0.7632 | 0.7502 | 0.6667 | 0.6744 | 0.6543 | 0.6242 | 0.6818 | 0.8685 | 0.6608 | 0.6634 |
| Pneumothorax | 0.5910 | 0.6215 | 0.6850 | 0.6154 | 0.6140 | 0.6074 | 0.6550 | 0.7831 | 0.6705 | 0.6413 | 0.6751 | 0.6067 | 0.7338 | 0.7703 | 0.6342 | 0.5999 |
| Edema | 0.9046 | 0.7184 | — | — | 0.7743 | 0.7679 | — | — | — | 0.6968 | 0.7440 | 0.6767 | 0.7429 | 0.9383 | 0.7668 | 0.7352 |

### 4.2 Target Cohort Positive Prevalence

| Pathology | PadChest (`N = 11,111`) | CheXpert (`N = 21,438`) | CXR-RAIT (`N = 3,248`) | MIMIC-CXR (`N = 1,419`) | X-Raydar (`N = 979`) | NIH (`N = 25,596`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Atelectasis | 596 (5.36%) | 3,154 (14.71%) | 215 (6.62%) | 420 (29.60%) | 254 (25.94%) | 3,279 (12.81%) |
| Cardiomegaly | 1,008 (9.07%) | 4,889 (22.81%) | 567 (17.46%) | 246 (17.34%) | 632 (64.56%) | 1,069 (4.18%) |
| Pleural Effusion | 717 (6.45%) | 15,510 (72.35%) | 534 (16.44%) | 463 (32.63%) | 548 (55.98%) | 4,658 (18.20%) |
| Consolidation | 180 (1.62%) | 1,371 (6.40%) | 1,874 (57.70%) | 113 (7.96%) | 501 (51.17%) | 1,815 (7.09%) |
| Pneumothorax | 39 (0.35%) | 1,294 (6.04%) | 18 (0.55%) | 53 (3.74%) | 43 (4.39%) | 2,665 (10.41%) |
| Edema | 137 (1.23%) | 6,226 (29.04%) | — | 244 (17.20%) | — | 925 (3.61%) |

On PadChest (`N = 11,111`), both `CheXpert → PadChest` (`0.7919` vs. `0.7734`) and `PadChest → PadChest` (`0.8908` vs. `0.8559`) achieve higher 6-pathology macro AUROC on physician-curated labels (`MethodLabel=Physician`, `N = 2,578`) than on automated RNN labels (`MethodLabel=RNN_model`, `N = 8,533`).

---

## 5. Discussion and Comparison with Literature

1. **Alignment with MICCAI 2026 (Jeong et al., [Paper 4786](https://papers.miccai.org/miccai-2026/paper/4786_paper.pdf)):**
   - On `CheXpert → NIH` (`test_list.txt`), our `No Adapt.` (`0.6457`) and `AdaBN` (`0.6685`) macro AUROCs closely match Jeong et al.'s Table 1 (`64.6` and `67.0`).
   - On `CheXpert → MIMIC-CXR`, our `No Adapt.` (`0.7138` vs. `66.7`) reflects our frontal-only Kaggle validation cohort (`N = 1,419`) vs. the official PhysioNet `MIMIC-CXR-JPG` test split.
2. **Why `AdaBN`, `CoTTA`, and `RoTTA` outperform unconstrained entropy minimization (`TENT`, `EATA`, `CoWA`):**
   - Gradient-free `AdaBN` recalibrates feature normalization without risking parameter collapse, improving 10 of 24 pairs (including `+0.0227` on `chexpert → nih` and `+0.0222` on `nih → cxr_rait`).
   - `CoTTA` and `RoTTA` preserve stability via slow teacher EMA (`0.999`) and stochastic restoration / memory replay.
   - `TENT`, `EATA`, and `CoWA` with fixed `lr = 1e-3` and uncalibrated `sigmoid(raw_logits)` improve short-stream adaptation (`chexpert → xraydar`, 16 batches: `+0.0178` to `+0.0201`), but accumulate drift over 174–400 batches on PadChest, CheXpert, and NIH. Per-pair learning-rate tuning (`[1e-4, 1e-2]`) and operating-point calibration are therefore critical for gradient-based TTA on large cohorts.

### 5.1 Post-Hoc Diagnostic Ablation on Test Sets (`ablate_tta_tuned.py`)

> **Protocol Note:** The ablation in this subsection (`scripts/ablate_tta_tuned.py`) swept hyperparameters directly on the target **test** splits and selected per-pair `lr` values. It is included solely as a post-hoc diagnostic of why `lr = 1e-3` collapsed; see **Section 5.2** for the leak-free, validation-tuned TTA benchmark.

To verify this hypothesis, we ran a follow-up ablation (`scripts/ablate_tta_tuned.py`) on four representative long-stream pairs (`174–400` batches) using lower learning rates (`lr = 1e-4`, `5e-5`), stronger Fisher regularization (`fisher_alpha = 500.0` for EATA), and a TorchTPU-safe elementwise `torch.where` implementation of XRV's `op_norm` (`op_threshs` calibration without `aten.index_put`):

| Pair | `No Adapt.` | Default `CoWA` (`1e-3`) | Tuned `CoWA` (`5e-5`, `op_norm`) | Tuned `TENT` (`5e-5`/`1e-4`) | Tuned `EATA` (`1e-4`, `fa=500`, `op_norm`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `chexpert → nih` (400 batches) | 0.6457 | 0.6248 (−0.0210) | **0.6640** (**+0.0183**) | **0.6632** (**+0.0175**) | **0.6599** (**+0.0141**) |
| `chexpert → padchest` (174 batches) | 0.7747 | 0.6024 (−0.1723) | **0.7757** (+0.0011) | **0.7805** (**+0.0059**, `1e-4`) | **0.7759** (+0.0013) |
| `padchest → chexpert` (335 batches) | 0.6858 | 0.5641 (−0.1217) | **0.6919** (**+0.0061**) | **0.6920** (**+0.0063**) | **0.6885** (+0.0027) |
| `padchest → nih` (400 batches) | **0.7126** | 0.5980 (−0.1147) | 0.6723 (−0.0404) | 0.6705 (−0.0421, `1e-4`) | 0.6526 (−0.0601) |

Lowering `lr` by 10×–20× and restoring `op_norm` calibration **eliminates entropy collapse** and turns `CoWA`, `TENT`, and `EATA` into consistent improvements over `No Adapt.` on `chexpert → nih` (`+0.0183`, matching MICCAI 2026 CoWA's `66.8` within `0.004`), `chexpert → padchest` (`+0.0059`), and `padchest → chexpert` (`+0.0063`). On `padchest → nih`, where even gradient-free `AdaBN` drops (`0.7126 → 0.6914`), replacing PadChest's source BN statistics with NIH's target BN statistics remains detrimental.

### 5.2 Leak-Free Validation-Tuned TTA Results (All 24 Pairs)

To evaluate tuned TTA without test-set leakage, we ran a two-stage protocol (`scripts/tune_tta_on_val.py` → `scripts/evaluate_tta_tuned_cross_domain.py`):

1. **Stage 1 (Validation-Only Selection):** Swept 16 configs (`TENT` & `CoWA`: `lr ∈ {1e-4, 5e-5, 2e-5}` × `op_norm ∈ {False, True}`; `EATA`: `lr ∈ {1e-4, 5e-5}` × `fisher_alpha ∈ {50, 500}`, `op_norm=True`) across **6 cross-domain validation pairs** on disjoint `val`/`valid` splits (`datafiles/chexpert/chexpert.sample.val.csv`, `N = 6,993`; PadChest `split == "valid"` frontal, with runtime zero-overlap assertions against `test`). One global configuration per method was locked (`chexpert/runs/tta_val_tuning/best_configs.json`):
   - **CoTTA:** `cotta_lr1e-03_opnorm` (`lr = 1e-3`, `op_norm = True`, val mean AUROC `0.7401`)
   - **RoTTA:** `rotta_lr5e-05_uncal` (`lr = 5e-5`, `op_norm = False`, val mean AUROC `0.7385`)
   - **TENT:** `tent_lr5e-05_opnorm` (`lr = 5e-5`, `op_norm = True`, val mean AUROC `0.7375`)
   - **EATA:** `eata_lr5e-05_fa500_opnorm` (`lr = 5e-5`, `fisher_alpha = 500.0`, `op_norm = True`, val mean AUROC `0.7367`)
   - **CoWA:** `cowa_lr2e-05_opnorm` (`lr = 2e-5`, `op_norm = True`, val mean AUROC `0.7354`)

2. **Stage 2 (Locked-Config Test Evaluation):** Evaluated those frozen configurations once across all 24 test pairs (`chexpert/runs/tta_tuned_cross_domain/summary.json` and `chexpert/runs/tta_tuned_cotta_rotta/summary.json`). Across the **20 cross-domain pairs**:

| Method | Locked Config | Cross-Domain Mean AUROC ± Std | Mean Δ vs. `No Adapt.` | Wins / 20 |
| --- | --- | ---: | ---: | ---: |
| `No Adapt.` | — | `0.6941 ± 0.0457` | — | — |
| `CoTTA` *(tuned)* | `lr=1e-3, op_norm` | **`0.6940 ± 0.0471`** | **`-0.0001`** | **12 / 20** |
| `RoTTA` *(tuned)* | `lr=5e-5, uncal` | **`0.6940 ± 0.0458`** | **`-0.0001`** | 10 / 20 |
| `TENT` *(tuned)* | `lr=5e-5, op_norm` | `0.6922 ± 0.0511` | `-0.0019` | 11 / 20 |
| `CoWA` *(tuned)* | `lr=2e-5, op_norm` | `0.6918 ± 0.0483` | `-0.0023` | 10 / 20 |
| `EATA` *(tuned)* | `lr=5e-5, fa=500, op_norm` | `0.6908 ± 0.0506` | `-0.0033` | 11 / 20 |

Compared to the uncalibrated `lr = 1e-3` baselines (`TENT` `0.6308`, `CoWA` `0.6266`, `EATA` `0.6350`), validation-tuned hyperparameters recover **`+0.0558` to `+0.0652` macro AUROC** across the 20 cross-domain pairs without peeking at any target test label. On the four representative long-stream pairs: `chexpert → nih` reaches `0.6644` (`CoWA`, `+0.0186`), `0.6634` (`EATA`, `+0.0177`), and `0.6632` (`TENT`, `+0.0175`); `padchest → chexpert` reaches `0.6952` (`CoWA`, `+0.0094`), `0.6928` (`EATA`, `+0.0070`), and `0.6920` (`TENT`, `+0.0063`); `chexpert → padchest` stays stable (`0.7754–0.7756` vs. `0.7747`); and `padchest → nih` still drops (`0.6589–0.6703` vs. `0.7126`).

---

## 6. Reproducibility and Artifacts

All scripts run in `/mnt/data/miniconda/envs/crl-cxr` on TorchTPU:

```bash
# Unadapted per-cohort evaluations (compiled TorchTPU inference)
/mnt/data/miniconda/envs/crl-cxr/bin/python scripts/evaluate_torchxrayvision_chexpert_padchest.py --device tpu --compile-model --batch-size 64
/mnt/data/miniconda/envs/crl-cxr/bin/python scripts/evaluate_torchxrayvision_rait_5pathologies.py --device tpu --compile-model --batch-size 64
/mnt/data/miniconda/envs/crl-cxr/bin/python scripts/evaluate_torchxrayvision_mimic.py --device tpu --compile-model --batch-size 64
/mnt/data/miniconda/envs/crl-cxr/bin/python scripts/evaluate_torchxrayvision_xraydar.py --device tpu --compile-model --batch-size 64
/mnt/data/miniconda/envs/crl-cxr/bin/python scripts/evaluate_torchxrayvision_nih.py --device tpu --compile-model --batch-size 64 --num-workers 8

# 24-pair TTA sweeps (CoWA, AdaBN, and TENT/CoTTA/EATA/RoTTA)
/mnt/data/miniconda/envs/crl-cxr/bin/python scripts/evaluate_cowa_cross_domain.py --device tpu --batch-size 64
/mnt/data/miniconda/envs/crl-cxr/bin/python scripts/evaluate_adabn_cross_domain.py --device tpu --batch-size 64
/mnt/data/miniconda/envs/crl-cxr/bin/python scripts/evaluate_tta_baselines_cross_domain.py --device tpu --batch-size 64

# Leak-free validation tuning (Stage 1) and locked-config 24-pair evaluation (Stage 2)
/mnt/data/miniconda/envs/crl-cxr/bin/python scripts/tune_tta_on_val.py --device tpu --batch-size 64
/mnt/data/miniconda/envs/crl-cxr/bin/python scripts/evaluate_tta_tuned_cross_domain.py --device tpu --batch-size 64
```

Outputs (`summary.json`, `comparison.csv`) are stored under `chexpert/runs/`:
- `chexpert/runs/cowa_densenet121_cross_domain/`
- `chexpert/runs/adabn_densenet121_cross_domain/`
- `chexpert/runs/tta_baselines_densenet121_cross_domain/`
- `chexpert/runs/tta_val_tuning/`
- `chexpert/runs/tta_tuned_cross_domain/`
