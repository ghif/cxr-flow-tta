"""Unit tests for Path B FiLM-conditional Rectified Flow & counterfactual utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from flow_tta.data.padchest import PadChestFlowDataset  # noqa: E402
from flow_tta.flow.rectified_flow import (  # noqa: E402
    counterfactual_edit,
    flow_matching_loss,
    sdedit_project,
)
from flow_tta.models.unet import UNet2D  # noqa: E402


def test_unet_and_flow() -> None:
    model = UNet2D(in_channels=1, base_channels=16, channel_mults=(1, 2, 4, 4), cond_dims=(4, 3, 8))
    x = torch.randn(2, 1, 224, 224)
    t = torch.tensor([0.3, 0.7])
    cond = torch.tensor([[1, 2, 3], [2, 1, 0]], dtype=torch.long)

    # Unconditional & conditional forward
    v_uncond = model(x, t, cond=None)
    v_cond = model(x, t, cond=cond)
    assert v_uncond.shape == x.shape
    assert v_cond.shape == x.shape

    # bfloat16 compatibility
    with torch.autocast("cpu", dtype=torch.bfloat16):
        v_bf16 = model(x, t, cond=cond)
        assert v_bf16.shape == x.shape

    # Flow-matching loss
    loss = flow_matching_loss(model, x, cond=cond, cond_drop_prob=0.5)
    assert loss.ndim == 0 and torch.isfinite(loss)

    # 3-step SDEdit with Layer 1 high-pass anchoring & Layer 2 classifier-logit guard
    dummy_clf = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(1, 6))
    proj = sdedit_project(
        model,
        x,
        t0=0.75,
        steps=3,
        cond=None,
        high_pass_beta=0.5,
        classifier=dummy_clf,
        gamma_path=0.1,
    )
    assert proj.shape == x.shape
    assert proj.min() >= -1.0 and proj.max() <= 1.0

    # Counterfactual edit
    cond_tgt = torch.tensor([[2, 1, 3], [1, 2, 0]], dtype=torch.long)
    cf = counterfactual_edit(model, x, cond_source=cond, cond_target=cond_tgt, t_inv=0.75, steps=2, cfg_scale=1.5)
    assert cf.shape == x.shape


def test_padchest_dataset_smoke() -> None:
    ds = PadChestFlowDataset(split="train", return_cond=True, max_samples=4)
    assert len(ds) == 4
    img, cond = ds[0]
    assert img.shape == (1, 224, 224)
    assert img.min() >= -1.0 and img.max() <= 1.0
    assert cond.shape == (3,)
    assert cond.dtype == torch.long


if __name__ == "__main__":
    test_unet_and_flow()
    test_padchest_dataset_smoke()
    print("ALL PATH B TESTS PASSED")
