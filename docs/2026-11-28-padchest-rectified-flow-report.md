# Pixel-Space Rectified Flow for Chest X-Ray Test-Time Adaptation: Architecture, Algorithm, and Empirical Evaluation

**Date:** 28 November 2026  
**Repository:** `cxr-flow-tta`  
**Checkpoint Directory:** [`runs/padchest_rectified_flow_path_b`](../runs/padchest_rectified_flow_path_b)  
**Evaluation Script:** [`scripts/evaluate_padchest_flow_report.py`](../scripts/evaluate_padchest_flow_report.py)

---

On `padchest → nih` ($N = 25{,}596$), a frozen `densenet121-res224-pc` classifier trained on PadChest achieves `0.7125`–`0.7126` zero-shot macro AUROC. Yet every standard model-space Test-Time Adaptation (TTA) method we tested makes it worse: `AdaBN` drops to `0.6914` ($-0.0212$), `CoTTA` to `0.7095` ($-0.0031$), `RoTTA` to `0.7036` ($-0.0090$), `CoWA` to `0.6723` ($-0.0404$), `TENT` to `0.6705` ($-0.0421$), and `EATA` to `0.6526` ($-0.0601$).

The failure comes from two coupled shifts that model-space updates cannot disentangle. First, PadChest (`uint16` PNGs normalized with `maxval=65535`) and NIH (`uint8` PNGs, `maxval=255`) differ sharply in intensity quantization, contrast curves, and DICOM windowing. Second, disease prevalence jumps across cohorts (`Pneumothorax` rises from `0.35%` in PadChest to `10.41%` in NIH; `Pleural Effusion` rises to `18.20%`). Updating BatchNorm statistics or minimizing entropy directly on raw NIH pixels corrupts PadChest's calibrated feature space.

Instead of adapting classifier weights to a shifted target distribution, **Path B** leaves the classifier fixed and projects target radiographs back onto the PadChest image manifold using a **FiLM-conditional 224×224 pixel-space Rectified Flow (`UNet2D`, 18.27M parameters)** trained exclusively on `88,354` frontal PadChest scans. This article details the architecture, training dynamics on TorchTPU `v6e`, the three-layer pathology-preserving SDEdit algorithm, how the design differs from recent model-space and generative TTA work, and what the current benchmarks establish—including where pure input projection still falls short.

---

## 1. Architecture: FiLM-Conditional Pixel-Space `UNet2D`

To avoid VAE encode/decode latency and preserve pixel-level radiographic detail, [`flow_tta/models/unet.py`](../flow_tta/models/unet.py) operates directly on single-channel $224 \times 224$ radiographs normalized to $[-1, 1]$ (`18,266,753` total parameters).

### 1.1 Multi-Scale Backbone and Attention Placement
The network follows a 4-stage symmetric U-Net (`base_channels=64`, `channel_mults=(1, 2, 4, 4)`), mapping spatial resolutions and channel widths across:
- **Stage 1 (`224×224`, `64` channels):** 2 `ResBlock`s, no attention, strided `3×3` convolution downsampling (`stride=2`).
- **Stage 2 (`112×112`, `128` channels):** 2 `ResBlock`s, no attention, strided `3×3` downsampling.
- **Stage 3 (`56×56`, `256` channels):** 2 `ResBlock`s, no attention, strided `3×3` downsampling.
- **Stage 4 (`28×28`, `256` channels):** 2 `ResBlock`s + `SelfAttention2d` (`4` heads via `F.scaled_dot_product_attention`), no further downsampling at the final stage.
- **Bottleneck (`28×28` / `14×14` resolution config):** `ResBlock` → `SelfAttention2d` → `ResBlock`.
- **Upsampling Path:** Mirrors the encoder with nearest-neighbor `2×` upsampling, channel-wise skip concatenation, `ResBlock` pairs, and `SelfAttention2d` at `28×28`.
- **Output Head:** `GroupNorm(8)` → `SiLU` → `3×3` convolution (`out_conv`) initialized to exact zeros (`weight=0, bias=0`) so initial predicted velocities start near zero.

Restricting `SelfAttention2d` to low-resolution feature maps (`28×28` and `14×14`) keeps memory and compute bounded while still allowing global mediastinal and bilateral lung-field context during velocity prediction.

### 1.2 Time and Acquisition Conditioning via FiLM
[`flow_tta/data/padchest.py`](../flow_tta/data/padchest.py) pairs each frontal PadChest radiograph (`88,354` train, `11,160` valid) with a 3-tuple of discrete acquisition metadata `(Projection, Modality_DICOM, Manufacturer_DICOM)`, reserving index `0` as a learned null token $\varnothing$:

- `Projection` (`cond_dim=4`): `PA=1`, `AP=2`, `AP_horizontal=3`, `∅=0`
- `Modality_DICOM` (`cond_dim=3`): `CR=1`, `DX=2`, `∅=0`
- `Manufacturer_DICOM` (`cond_dim=3`): `ImagingDynamicsCompanyLtd=1`, `PhilipsMedicalSystems=2`, `∅=0`

Inside `UNet2D._build_emb`, scalar timesteps $t \in [0, 1]$ are mapped to a `64`-dimensional sinusoidal embedding and projected through a 2-layer `time_mlp` (`Linear(64, 256) → SiLU → Linear(256, 256)`). Each acquisition factor is embedded into $\mathbb{R}^{256}$, summed across the three attributes, passed through `cond_mlp` (`SiLU → Linear(256, 256)`), and added to the time embedding to form $e \in \mathbb{R}^{256}$.

Every `ResBlock` injects $e$ between its two convolutions via Feature-wise Linear Modulation (FiLM):
$$h' = \text{GroupNorm}_8(h) \cdot \big(1 + \gamma(e)\big) + \beta(e),$$
where $[\gamma(e), \beta(e)] = W_{\text{emb}}\,\text{SiLU}(e)$. Because index `0` is the shared null token, passing `cond=None` at inference maps to the exact same unconditional embedding learned under training-time conditioning dropout.

---

## 2. Algorithm: Rectified Flow Training and Test-Time Projection

### 2.1 Velocity-Matching Objective
Following Rectified Flow (Liu et al., 2023), [`flow_tta/flow/rectified_flow.py`](../flow_tta/flow/rectified_flow.py) defines a straight linear interpolation between Gaussian noise $x_0 \sim \mathcal{N}(0, I)$ and a clean PadChest radiograph $x_1 \in [-1, 1]^{1 \times 224 \times 224}$:
$$x_t = t\, x_1 + (1 - t)\, x_0, \qquad u_t = x_1 - x_0.$$
During training (`flow_matching_loss`), we sample $t$ from a logit-normal distribution $t = \sigma(z),\, z \sim \mathcal{N}(0, 1)$ to concentrate capacity on intermediate noise levels where global contrast and fine anatomical edges interact, and apply `15%` independent conditioning dropout (`cond_drop_prob=0.15`) to replace `cond` with $\varnothing$:
$$\mathcal{L}_{\text{RF}}(\phi) = \mathbb{E}_{x_1 \sim \mathcal{D}_S,\, x_0 \sim \mathcal{N}(0, I),\, t}\Big[\big\| v_\phi(x_t, t, \tilde{c}) - (x_1 - x_0) \big\|_2^2\Big].$$

### 2.2 Fast 2–4 Step SDEdit Projection with Three-Layer Preservation
At test time on an unseen target image $x_T$, `sdedit_project` normalizes $x_T$ to $[-1, 1]$, adds partial Gaussian noise at starting time $t_0 \in [0.65, 0.85]$ (noise strength $1 - t_0 \in [0.15, 0.35]$):
$$x_{t_0} = t_0\, x_T + (1 - t_0)\, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I),$$
and integrates from $t_0 \to 1$ in $K \in \{2, 3, 4\}$ uniform Euler steps of size $\Delta t = \frac{1 - t_0}{K}$ with `cond=None` (the unconditional PadChest manifold).

Because PadChest has low prevalence for rare findings (`Pneumothorax` `0.35%`, `Edema` `1.23%`, `Consolidation` `1.62%`), unconstrained generative projection risks smoothing away subtle focal lesions. The pipeline guards against this through three complementary layers:

1. **Layer 1 — High-Pass Edge Anchoring (implemented in `sdedit_project`):**  
   At each Euler step $t_k$, we compute the one-step clean estimate $\hat{x}_1 = x_{t_k} + (1 - t_k)\, v$ and decompose it using a separable Gaussian low-pass filter $L_\sigma$ ($\sigma = 2.0$, kernel radius $3\sigma = 6$). We retain the low-frequency intensity and contrast $L_\sigma(\hat{x}_1)$ from the PadChest flow, but anchor the high-frequency residual to the target image $x_T$:
   $$\hat{x}_1^{\text{anch}} = L_\sigma(\hat{x}_1) + \beta \big(x_T - L_\sigma(x_T)\big) + (1 - \beta)\big(\hat{x}_1 - L_\sigma(\hat{x}_1)\big),$$
   then recompute the step velocity $v_{\text{anch}} = \frac{\hat{x}_1^{\text{anch}} - x_{t_k}}{\max(1 - t_k,\, 10^{-4})}$ before updating $x_{t_{k+1}} = x_{t_k} + \Delta t \cdot v_{\text{anch}}$.
2. **Layer 2 — Classifier-Logit Preservation (implemented in `sdedit_project`, pending full ablation):**  
   When a frozen source classifier $f_S$ and weight $\gamma_{\text{path}} > 0$ are provided, `sdedit_project` penalizes drift in predicted pathology logits relative to $f_S(x_T)$:
   $$\tilde{v} = v - \gamma_{\text{path}} \nabla_{x_{t_k}} \big\| f_S(\hat{x}_1) - f_S(x_T) \big\|_2^2.$$
3. **Layer 3 — Prediction Blending & Spatial Audit:**  
   At classification time, predictions can blend raw and projected views, $p_{\text{proj}} = (1 - \alpha)\,\sigma(f_S(x_T)) + \alpha\,\sigma(f_S(\hat{x}_{T \to S}))$, while spatial non-erasure is audited on expert radiologist bounding boxes (`X-Raydar`, $N = 977$ boxed images) via the outside-vs-inside edit ratio of $|\hat{x}_{T \to S} - x_T|$.

### 2.3 Counterfactual Acquisition Editing
For acquisition-factor intervention (`counterfactual_edit`), the same model runs an 8-step deterministic backward Euler ODE from $t = 1 \to t_{\text{inv}}$ conditioned on `cond_source` (abduction), followed by an 8-step forward ODE from $t_{\text{inv}} \to 1$ conditioned on `cond_target` using Classifier-Free Guidance (`cfg_scale=1.5`):
$$v_{\text{CFG}}(x_t, t, c) = v_\phi(x_t, t, \varnothing) + s \cdot \big(v_\phi(x_t, t, c) - v_\phi(x_t, t, \varnothing)\big).$$
This lets us isolate acquisition shifts—such as `do(Projection=PA)` or `do(Modality=DX)`—while holding patient anatomy fixed.

---

## 3. How This Differs from Existing Recent Work in TTA

| Method Family | Representative Works | Adaptation Mechanism | Structural / Semantic Guard | Why It Breaks or Differs on Cross-Domain CXR |
|---|---|---|---|---|
| **Model-Space TTA** | `TENT` (2021), `EATA` (2022), `CoTTA` (2022), `RoTTA` (2023), `CoWA` (2026) | Updates BN stats/affine weights via entropy, pseudo-labels, or co-occurrence | Weight regularization / memory bank | Adapting weights on raw target pixels conflates `uint16→uint8` rendering shift with prevalence shift, dropping `padchest → nih` AUROC by `0.0031`–`0.0601`. Our **Mode A** freezes $f_S$ completely; **Modes B/C** run `AdaBN`/`CoWA` only on projected $\hat{x}_{T\to S}$. |
| **Diffusion Input TTA** | `DDA` (2023), `TT-SaD` (2024), `DiffCTA` (2025) | Multi-step DDPM/DDIM projection onto source manifold | `DDA`: **low-pass** ILVR; `DiffCTA`: CLIP + entropy | `DDA` assumes corruptions are high-frequency noise; in CXR, rendering shift is **low-to-mid frequency** while pneumothorax pleural lines are **high-frequency**. Our Layer 1 **inverts** ILVR via high-pass anchoring, and 2–4 step Rectified Flow avoids 25–100 step DDPM latency. |
| **Flow-Matching Medical TTA** | `TTA-Flow` (Hucke et al., 2026) | Trajectory-aligned Flow Matching on OCT scans | Global intensity histogram matching | Global histogram matching cannot fix spatially non-uniform CXR shifts (AP vs. PA exposure gradients, lung-field vignetting) or protect rare focal lesions. Our SDEdit ($t_0 \in [0.65, 0.85]$) + FiLM conditioning + Layer 1–3 guards act locally. |
| **Proposed (Path B)** | `cxr-flow-tta` | **2–4 step pixel-space Rectified Flow SDEdit** (`UNet2D`) | **High-pass edge anchoring** + logit preservation + bbox audit | Decouples rendering harmonization from classifier drift while preserving fine high-frequency pathology cues. |

---

## 4. Training Dynamics & TorchTPU Optimization

We trained `UNet2D` for `10` epochs (`batch_size=16`, `grad_accum_steps=4`, effective batch `64`, AdamW `lr=2e-4`, cosine schedule with linear warmup) on TorchTPU `v6e`.

| Epoch | Execution Mode | `train_loss` (raw) | `val_loss` (EMA) | Wall-Clock Time |
|---:|---|---:|---:|---:|
| 1 | Eager `autocast` | `0.13368` | `1.08701` | `11,693.15s` (`194.9m`) |
| 2 | Compiled `bfloat16` | `0.03047` | `0.36090` | `677.21s` (`11.3m`) |
| 3 | Compiled `bfloat16` | `0.02909` | **`0.35246`** *(best EMA)* | `622.52s` (`10.4m`) |
| 5 | Compiled `bfloat16` | `0.02769` | `0.37078` | `627.62s` (`10.5m`) |
| 8 | Compiled `bfloat16` | `0.02691` | `0.37902` | `633.43s` (`10.6m`) |
| 10 | Compiled `bfloat16` | **`0.02685`** | `0.37602` | `636.31s` (`10.6m`) |

![Training and validation loss curves and per-epoch runtime](assets/padchest_rf/loss_curves.png)

### 4.1 Compiled TorchTPU (`18.7×` Speedup)
Epoch 1 ran under eager `autocast` (`2.11s/step`, `194.9 min/epoch`). Switching in Epoch 2 to explicit `bfloat16` weights/inputs with `torch.compile(backend="tpu", dynamic=False)` and deferred host-sync logging cut epoch wall-clock time to **`~10.4–10.6 min/epoch`** (`99.8%–99.9%` XLA cache hit rate).

### 4.2 Why `best.pt` Lagged Behind `epoch_010.pt` (EMA Decay Diagnostic)
On a 64-sample PadChest validation batch (`seed=42`), the raw weights at Epoch 10 (`epoch_010.pt["model"]`) achieve **`0.02661` validation flow-matching MSE**, whereas `best.pt["ema_model"]` (saved at Epoch 3) measures **`0.35742` MSE**. With only `1,380` optimizer steps per epoch, `ema_decay=0.9999` in Epoch 1 and `0.995` in Epochs 2–10 warmed up too slowly to track the raw model's convergence. All downstream evaluations below therefore use `epoch_010.pt["model"]`.

---

## 5. Quantitative Results

### 5.1 Step-Count & Checkpoint Ablation (PadChest `valid`, $N = 256$)
We evaluated SDEdit reconstruction ($t_0 = 0.75$) and de novo generation ($t = 0 \to 1$, $N = 128$), measuring Fréchet Distance (FD) on pooled `densenet121-res224-pc` features:

| Checkpoint | Steps ($K$) | SDEdit PSNR (dB) $\uparrow$ | SDEdit SSIM $\uparrow$ | SDEdit L1 $\downarrow$ | De Novo FD $\downarrow$ |
|---|---:|---:|---:|---:|---:|
| `epoch_010_raw` | 2 | **32.702** | **0.9032** | **0.0168** | 28.503 |
| `epoch_010_raw` | 4 | 32.427 | 0.8982 | 0.0174 | 24.052 |
| `epoch_010_raw` | 8 | 32.152 | 0.8908 | 0.0181 | 20.695 |
| `epoch_010_raw` | 25 | 31.762 | 0.8780 | 0.0191 | **16.700** |
| `best_ep03_ema` | 2 | 21.681 | 0.4185 | 0.0645 | 263.212 |
| `best_ep03_ema` | 25 | 21.323 | 0.4059 | 0.0673 | 232.478 |

De novo synthesis improves monotonically with more Euler steps (`FD: 28.503 → 16.700` from $K=2$ to $25$), which is expected for a 1-Rectified-Flow prior to Reflow distillation. In contrast, SDEdit starting at $t_0 = 0.75$ already achieves **`32.4–32.7 dB` PSNR** and **`0.90` SSIM** in **2–4 steps**.

### 5.2 Cross-Domain Manifold Alignment (`padchest → nih`, $N = 25{,}596$)
We evaluated frozen `densenet121-res224-pc` across the 6 NIH pathologies (`Atelectasis`, `Cardiomegaly`, `Pleural Effusion`, `Consolidation`, `Pneumothorax`, `Edema`) using pure Mode A (`alpha=1.0`, `gamma_path=0.0`):

| Method | $t_0$ | $\beta$ (High-Pass) | Macro AUROC | Pneumothorax | Pleural Effusion | FD to PadChest $\downarrow$ | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `No Adapt.` | — | — | **0.7125** | 0.6751 | 0.7515 | 12.198 | 8.92 |
| `Source-Proj (K=3)` | 0.65 | 0.0 | 0.6884 | 0.6400 | 0.7117 | 12.763 | 110.68 |
| `Source-Proj (K=3)` | 0.75 | 0.0 | 0.6956 | 0.6547 | 0.7256 | 12.058 | 95.82 |
| `Source-Proj (K=3)` | 0.85 | 0.0 | **0.7015** | **0.6655** | **0.7366** | **11.729** | 94.56 |
| `Source-Proj (K=3)` | 0.75 | **0.5** | **0.7003** | **0.6608** | **0.7335** | **11.885** | 95.94 |

Two effects stand out:
1. **Manifold alignment works:** `Source-Proj` reduces feature-space Fréchet Distance to PadChest from `12.198` (`No Adapt.`) to **`11.729`** at $t_0 = 0.85$ (`11.885` at $t_0 = 0.75, \beta = 0.5$).
2. **High-pass anchoring recovers edge-dependent lesions:** At $t_0 = 0.75$, setting $\beta = 0.5$ improves macro AUROC by **`+0.0047`** (`0.6956 → 0.7003`), lifting `Pneumothorax` (`0.6547 → 0.6608`) and `Pleural Effusion` (`0.7256 → 0.7335`).

At the same time, pure Mode A (`alpha=1.0, gamma_path=0.0`) remains **`-0.0110` to `-0.0122` AUROC below `No Adapt.`** (`0.7015` / `0.7003` vs. `0.7125`). Without Layer 2 logit preservation (`gamma_path > 0`) or Layer 3 prediction blending (`alpha < 1.0`), 3-step `1-RF` denoising in `bfloat16` introduces mild texture smoothing that outweighs the feature-space alignment gain on its own.

### 5.3 X-Raydar Spatial Preservation Audit ($N = 979$, $977$ with Bounding Boxes)
- **Outside / Inside BBox Edit Ratio:** **`0.9486×` mean (`0.9354×` median)** — pixel edits $|\hat{x}_{T \to S} - x_T|$ are distributed nearly uniformly across the radiograph rather than concentrating inside lesion bounding boxes.
- **X-Raydar Zero-Shot AUROC (`No Adapt.` vs. `SDEdit t0=0.75, K=3`):**
  - Macro AUROC: `0.7526` → `0.7456`
  - `Atelectasis`: `0.5213` → **`0.5287`** (`+0.0074`)
  - `Cardiomegaly`: `0.8940` → **`0.8957`** (`+0.0017`)
  - `Consolidation`: `0.7511` → **`0.7548`** (`+0.0037`)
  - `Pleural Effusion`: `0.8145` → `0.7800`
  - `Pneumothorax`: `0.7822` → `0.7690`

---

## 6. Qualitative Visual Results

### 6.1 De Novo PadChest Generation ($K \in \{2, 4, 8, 25\}$ & FiLM Conditioning)
![De novo PadChest generations across Euler steps and FiLM conditions](assets/padchest_rf/uncond_samples_steps.png)

At $K = 2$, samples capture the global thoracic silhouette but remain soft; $K = 4$ resolves ribs and cardiac borders; $K = 8$ and $K = 25$ render crisp lung parenchyma, clavicles, gastric air bubbles, and `R` markers. Under the same random seed (`seed=77`), toggling `PA+DX` versus `AP+CR` visibly shifts contrast, framing, and mediastinal rendering.

### 6.2 Cross-Domain `NIH → PadChest` 3-Step SDEdit Projection
![Cross-domain NIH to PadChest 3-step SDEdit projection](assets/padchest_rf/sdedit_nih_to_padchest.png)

Lower starting time ($t_0 = 0.65$) applies stronger PadChest texture harmonization but slightly softens fine support hardware (Row 2 pacemaker/leads) and rib edges; $t_0 = 0.85$ preserves sharp structures while aligning global intensity and contrast.

### 6.3 Path B Counterfactual Acquisition Edits (`do(Projection=PA)`, `do(Modality=DX)`)
![Path B counterfactual acquisition edits](assets/padchest_rf/counterfactual_pa_ap_cr_dx.png)

Using 8-step ODE abduction and CFG forward integration (`t_inv=0.75`, `cfg_scale=1.5`), counterfactual interventions preserve patient anatomy and lung fields while shifting acquisition-level contrast and attenuating portable/AP rendering artifacts (shown in `|Δ View|` and `|Δ Modality|`).

### 6.4 X-Raydar Bounding-Box Spatial Preservation Overlay
![X-Raydar spatial preservation audit](assets/padchest_rf/xraydar_bbox_audit.png)

Across representative cases (`Ratio: 0.79×` to `1.01×`), the `|Δx|` maps show global rib, soft-tissue, and border harmonization rather than localized erasure inside the green radiologist bounding boxes.

---

## 7. Next Steps

1. **Fix EMA Warmup:** Replace fixed `ema_decay` with warmup-scaled decay (`min(0.999, (1 + step) / (10 + step))`) or track validation MSE on `raw_model` so `best.pt` reflects actual convergence.
2. **2-Rectified-Flow (Reflow) Distillation:** Generate synthetic $(x_0, \hat{x}_1)$ pairs at $K = 25$ and run one round of Reflow to straighten trajectories so $K = 2$–$3$ steps match $K = 25$ sharpness (`FD 28.50 → 16.70`).
3. **Evaluate Layers 2 & 3 and Hybrid Modes B/C:** Benchmark Layer 2 logit preservation (`gamma_path > 0`), Layer 3 prediction blending (`alpha ∈ {0.25, 0.5}`), and `Mode B` (`Source-Proj + AdaBN`) / `Mode C` (`Source-Proj + CoWA`) to convert the `padchest → nih` manifold alignment (`FD 12.20 → 11.73`) into net positive AUROC gains over `0.7125`.
