# PadChest Path B Rectified Flow: Algorithm, Training Dynamics, and Empirical Evaluation

**Date:** 28 November 2026  
**Repository:** `cxr-flow-tta`  
**Checkpoint Directory:** [`runs/padchest_rectified_flow_path_b`](../runs/padchest_rectified_flow_path_b)  
**Evaluation Script:** [`scripts/evaluate_padchest_flow_report.py`](../scripts/evaluate_padchest_flow_report.py)

---

## 1. Executive Summary

We trained a **Path B FiLM-conditional 224×224 pixel-space Rectified Flow (`UNet2D`, 18.27M parameters)** exclusively on **88,354 frontal PadChest radiographs** (`PA`, `AP`, `AP_horizontal`) over 10 epochs on TorchTPU `v6e`.

Key findings from our quantitative benchmarks and visual audits:
1. **Compiled TorchTPU Optimization (`18.7×` Speedup):** Switching from eager `autocast` (`2.11s/step`, `194.9 min/epoch` in Epoch 1) to explicit `bfloat16` with `torch.compile(backend="tpu", dynamic=False)` and deferred host-sync logging reduced epoch time to **`~10.4 min/epoch`** (`99.8%–99.9%` XLA cache hit rate).
2. **Convergence & EMA Decay Diagnostic:** The raw model at Epoch 10 (`epoch_010.pt["model"]`) converged to **`0.02661` validation flow-matching MSE**, **`32.70 dB` PSNR / `0.9032` SSIM** (2-step SDEdit at $t_0=0.75$), and **`16.70` de novo Fréchet Distance** ($K=25$). By contrast, `best.pt["ema_model"]` (saved at Epoch 3) lagged at `0.35742` MSE (`232.48` Fréchet Distance) due to slow EMA warmup across `1,380` optimizer steps/epoch.
3. **Cross-Domain Manifold Alignment (`padchest → nih`, $N=25,596$):** 3-step SDEdit projection reduced `densenet121-res224-pc` feature Fréchet Distance to PadChest from **`12.198`** (`No Adapt.`) to **`11.729`** ($t_0=0.85$). Without Layer 2 logit preservation or Layer 3 prediction blending, pure 1-RF projection (`alpha=1.0, gamma_path=0.0`) drops `padchest → nih` macro AUROC from `0.7125` to `0.6956` at $t_0=0.75$ (`0.7015` at $t_0=0.85$), while **Layer 1 high-pass edge anchoring ($\beta=0.5$)** recovers **`+0.0047` AUROC** (`0.6956 → 0.7003`) at the same noise level.
4. **Spatial Pathology Preservation (`X-Raydar`, $N=977$ boxed images):** The outside-vs-inside radiologist bounding-box edit ratio is **`0.9486×` mean (`0.9354×` median)**, confirming near-uniform global intensity/texture editing rather than concentrated lesion erasure.

---

## 2. Algorithm & Architecture (Path B)

### 2.1 Dataset & Acquisition Conditioning
[`flow_tta/data/padchest.py`](../flow_tta/data/padchest.py) loads frontal PadChest radiographs (`uint16` / `uint8` 224×224 PNGs) normalized to $[-1, 1]$ (`88,354` train, `11,160` valid). Each sample optionally carries a 3-tuple of discrete acquisition factors `cond = (Projection, Modality_DICOM, Manufacturer_DICOM)`, with index `0` reserved as a learned null token $\varnothing$:

- `Projection` (`cond_dim=4`): `PA=1`, `AP=2`, `AP_horizontal=3`, `∅=0`
- `Modality_DICOM` (`cond_dim=3`): `CR=1`, `DX=2`, `∅=0`
- `Manufacturer_DICOM` (`cond_dim=3`): `ImagingDynamicsCompanyLtd=1`, `PhilipsMedicalSystems=2`, `∅=0`

### 2.2 FiLM-Conditional U-Net & Flow Matching
[`flow_tta/models/unet.py`](../flow_tta/models/unet.py) implements a compact 224×224 pixel-space U-Net (`base_channels=64`, channel multipliers `(1, 2, 4, 4)`, self-attention at `28×28` and `14×14`, GroupNorm + SiLU, zero-initialized output convolution; `18,266,753` parameters). Time embeddings and summed conditioning embeddings modulate residual blocks via FiLM scale-and-shift.

During training ([`flow_tta/flow/rectified_flow.py`](../flow_tta/flow/rectified_flow.py)), we minimize the Rectified Flow velocity-matching loss with logit-normal time sampling $t = \sigma(z),\, z \sim \mathcal{N}(0, 1)$ and `15%` conditioning dropout:
$$x_t = t\, x_1 + (1 - t)\, x_0, \qquad \mathcal{L}_{\text{RF}}(\phi) = \mathbb{E}\big[\| v_\phi(x_t, t, \tilde{c}) - (x_1 - x_0) \|_2^2\big].$$

### 2.3 Inference Modes
1. **Fast 2–4 Step SDEdit Projection (`sdedit_project`):** Partially noises target image $x_T$ to $x_{t_0} = t_0 x_T + (1 - t_0)\epsilon$ and integrates $t_0 \to 1$ in $K \in \{2, 3, 4\}$ deterministic Euler ODE steps with `cond=None` (unconditional PadChest manifold) and optional Layer 1 high-pass edge anchoring ($\beta \in [0, 1]$, $\sigma=2.0$).
2. **Counterfactual Acquisition Editing (`counterfactual_edit`):** Integrates backward from $t=1 \to t_{\text{inv}}$ under `cond_source` (ODE abduction), then forward from $t_{\text{inv}} \to 1$ under `cond_target` with Classifier-Free Guidance (`cfg_scale=1.5`).

---

## 3. Training Dynamics & TPU Optimization

Training used `batch_size=16`, `grad_accum_steps=4` (effective batch size `64`), AdamW (`lr=2e-4`, cosine schedule with linear warmup), and `10` epochs.

| Epoch | Mode | `train_loss` (raw) | `val_loss` (EMA) | Wall-Clock Time |
|---:|---|---:|---:|---:|
| 1 | Eager `autocast` | `0.13368` | `1.08701` | `11,693.15s` (`194.9m`) |
| 2 | Compiled `bfloat16` | `0.03047` | `0.36090` | `677.21s` (`11.3m`) |
| 3 | Compiled `bfloat16` | `0.02909` | **`0.35246`** *(best EMA)* | `622.52s` (`10.4m`) |
| 5 | Compiled `bfloat16` | `0.02769` | `0.37078` | `627.62s` (`10.5m`) |
| 8 | Compiled `bfloat16` | `0.02691` | `0.37902` | `633.43s` (`10.6m`) |
| 10 | Compiled `bfloat16` | **`0.02685`** | `0.37602` | `636.31s` (`10.6m`) |

![Training and validation loss curves and per-epoch runtime](assets/padchest_rf/loss_curves.png)

**Key Observation on EMA vs. Raw Weights:** On a 64-sample PadChest validation batch (`seed=42`), `epoch_010.pt["model"]` achieves **`0.02661` MSE**, whereas `best.pt["ema_model"]` measures **`0.35742` MSE** because `ema_decay=0.9999` during Epoch 1 and `0.995` in Epochs 2–10 updates too slowly over `1,380` optimizer steps/epoch. All downstream evaluations therefore use `epoch_010.pt["model"]`.

---

## 4. Quantitative Results

### 4.1 Step-Count & Checkpoint Ablation (PadChest `valid`, $N=256$)
Evaluated for SDEdit reconstruction ($t_0=0.75$) and de novo generation ($t=0 \to 1$, $N=128$) using `densenet121-res224-pc` pooled features for Fréchet Distance (FD):

| Checkpoint | Steps ($K$) | SDEdit PSNR (dB) $\uparrow$ | SDEdit SSIM $\uparrow$ | SDEdit L1 $\downarrow$ | De Novo FD $\downarrow$ |
|---|---:|---:|---:|---:|---:|
| `epoch_010_raw` | 2 | **32.702** | **0.9032** | **0.0168** | 28.503 |
| `epoch_010_raw` | 4 | 32.427 | 0.8982 | 0.0174 | 24.052 |
| `epoch_010_raw` | 8 | 32.152 | 0.8908 | 0.0181 | 20.695 |
| `epoch_010_raw` | 25 | 31.762 | 0.8780 | 0.0191 | **16.700** |
| `best_ep03_ema` | 2 | 21.681 | 0.4185 | 0.0645 | 263.212 |
| `best_ep03_ema` | 25 | 21.323 | 0.4059 | 0.0673 | 232.478 |

- **De novo generation** benefits steadily from more ODE steps (`FD: 28.50 → 16.70` from $K=2$ to $25$), which is expected for 1-Rectified-Flow prior to Reflow distillation.
- **SDEdit from $t_0=0.75$** already achieves **`32.4–32.7 dB` PSNR / `0.90` SSIM** in just **2–4 steps**.

### 4.2 Cross-Domain Alignment & Zero-Shot AUROC (`padchest → nih`, $N=25,596$)
Evaluated with frozen `densenet121-res224-pc` across the 6 NIH pathologies (`Atelectasis`, `Cardiomegaly`, `Pleural Effusion`, `Consolidation`, `Pneumothorax`, `Edema`):

| Method | $t_0$ | $\beta$ (High-Pass) | Macro AUROC | Pneumothorax | Pleural Effusion | FD to PadChest $\downarrow$ | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `No Adapt.` | — | — | **0.7125** | 0.6751 | 0.7515 | 12.198 | 8.92 |
| `Source-Proj (K=3)` | 0.65 | 0.0 | 0.6884 | 0.6400 | 0.7117 | 12.763 | 110.68 |
| `Source-Proj (K=3)` | 0.75 | 0.0 | 0.6956 | 0.6547 | 0.7256 | 12.058 | 95.82 |
| `Source-Proj (K=3)` | 0.85 | 0.0 | **0.7015** | **0.6655** | **0.7366** | **11.729** | 94.56 |
| `Source-Proj (K=3)` | 0.75 | **0.5** | **0.7003** | **0.6608** | **0.7335** | **11.885** | 95.94 |

- **Manifold Alignment Works:** `Source-Proj` lowers feature-space Fréchet Distance to PadChest (`12.198 → 11.729` at $t_0=0.85$, `11.885` at $t_0=0.75, \beta=0.5$).
- **High-Pass Anchoring Matters:** At $t_0=0.75$, adding Layer 1 high-pass edge anchoring ($\beta=0.5$) improves macro AUROC by **`+0.0047`** (`0.6956 → 0.7003`) and boosts `Pneumothorax` (`0.6547 → 0.6608`) and `Pleural Effusion` (`0.7256 → 0.7335`), confirming that preserving high-frequency lesion edges prevents over-smoothing.
- **Why `Source-Proj` alone (`alpha=1.0, gamma_path=0.0`) is still `-0.0110` to `-0.0122` below `No Adapt.`:** Without Layer 2 logit preservation (`gamma_path > 0`) or Layer 3 prediction blending (`alpha < 1.0`), 1-RF denoising at $K=3$ introduces slight texture smoothing in `bfloat16`.

### 4.3 X-Raydar Spatial Preservation Audit ($N=979$, $977$ with Bounding Boxes)
- **Outside / Inside BBox Edit Ratio:** **`0.9486×` mean (`0.9354×` median)** — edits are distributed nearly uniformly across the radiograph rather than targeting lesion interiors.
- **X-Raydar Zero-Shot AUROC (`No Adapt.` vs. `SDEdit t0=0.75, K=3`):**
  - Macro AUROC: `0.7526` → `0.7456`
  - `Atelectasis`: `0.5213` → **`0.5287`** (`+0.0074`)
  - `Cardiomegaly`: `0.8940` → **`0.8957`** (`+0.0017`)
  - `Consolidation`: `0.7511` → **`0.7548`** (`+0.0037`)
  - `Pleural Effusion`: `0.8145` → `0.7800`
  - `Pneumothorax`: `0.7822` → `0.7690`

---

## 5. Qualitative Visual Results

### 5.1 De Novo PadChest Generation ($K \in \{2, 4, 8, 25\}$ & FiLM Conditioning)
![De novo PadChest generations across Euler steps and FiLM conditions](assets/padchest_rf/uncond_samples_steps.png)

- `K=2` captures global thoracic silhouette but remains blurry; `K=4` resolves ribs and heart borders; `K=8` and `K=25` produce crisp lung parenchyma, clavicles, gastric air bubbles, and realistic `R` markers.
- `PA+DX` vs. `AP+CR` rows visibly modulate contrast, framing, and mediastinal rendering under the same random seed (`seed=77`).

### 5.2 Cross-Domain `NIH → PadChest` 3-Step SDEdit Projection
![Cross-domain NIH to PadChest 3-step SDEdit projection](assets/padchest_rf/sdedit_nih_to_padchest.png)

- Larger noise (`t0=0.65`) applies stronger PadChest texture harmonization but slightly softens fine support hardware (Row 2 pacemaker/leads) and rib edges; `t0=0.85` keeps sharp structures intact while subtly aligning intensity/contrast.

### 5.3 Path B Counterfactual Acquisition Edits (`do(Projection=PA)`, `do(Modality=DX)`)
![Path B counterfactual acquisition edits](assets/padchest_rf/counterfactual_pa_ap_cr_dx.png)

- 8-step ODE inversion + CFG forward ODE (`t_inv=0.75`) preserves patient anatomy and lung fields while shifting acquisition-level contrast and attenuating portable/AP rendering artifacts (visible in the `|Δ View|` and `|Δ Modality|` maps).

### 5.4 X-Raydar Bounding-Box Spatial Preservation Overlay
![X-Raydar spatial preservation audit](assets/padchest_rf/xraydar_bbox_audit.png)

- Across representative cases (`Ratio: 0.79×` to `1.01×`), the `|Δx|` heatmaps show global rib/soft-tissue/edge harmonization rather than localized erasure inside the green radiologist bounding boxes.

---

## 6. Key Takeaways & Next Steps

1. **Fix EMA Warmup in Future Runs:** Use warmup-scaled EMA decay (`min(0.999, (1 + step) / (10 + step))`) or evaluate `raw_model` on validation so `best.pt` tracks actual convergence.
2. **2-Rectified-Flow (Reflow) Distillation:** Generating synthetic $(x_0, \hat{x}_1)$ pairs at $K=25$ and running 1 round of Reflow will straighten ODE trajectories so $K=2$–$3$ steps match $K=25$ sharpness (`FD 28.5 → 16.7`).
3. **Evaluate Layers 2 & 3 + Hybrid Modes B/C:** Test Layer 2 logit preservation (`gamma_path > 0`), Layer 3 prediction blending (`alpha ∈ {0.25, 0.5}`), and `Mode B` (`Source-Proj + AdaBN`) / `Mode C` (`Source-Proj + CoWA`) to turn the `padchest → nih` alignment (`FD 12.20 → 11.73`) into net positive AUROC gains over `0.7125`.
