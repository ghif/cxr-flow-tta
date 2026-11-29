"""Rectified Flow training, 2-4 step SDEdit projection, and counterfactual editing."""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


def gaussian_low_pass(x: torch.Tensor, sigma: float = 2.0) -> torch.Tensor:
    """Separable Gaussian low-pass filter for Layer 1 frequency-band anchoring."""
    if sigma <= 0:
        return x
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()
    c = x.shape[1]
    k_x = kernel_1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    k_y = kernel_1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    padded = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    blurred = F.conv2d(padded, k_x, groups=c)
    padded = F.pad(blurred, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(padded, k_y, groups=c)


def flow_matching_loss(
    model: nn.Module,
    x1: torch.Tensor,
    cond: torch.Tensor | None = None,
    cond_drop_prob: float = 0.15,
    logit_normal_t: bool = True,
) -> torch.Tensor:
    """Compute Rectified Flow velocity-matching loss along x_t = t * x1 + (1 - t) * x0."""
    b = x1.shape[0]
    x0 = torch.randn_like(x1)
    if logit_normal_t:
        t = torch.sigmoid(torch.randn((b,), device=x1.device, dtype=x1.dtype))
    else:
        t = torch.rand((b,), device=x1.device, dtype=x1.dtype)
    t_view = t.view(b, 1, 1, 1)
    x_t = t_view * x1 + (1.0 - t_view) * x0
    target = x1 - x0

    if cond is not None and cond_drop_prob > 0.0:
        drop_mask = torch.rand((b, 1), device=cond.device) < cond_drop_prob
        cond = torch.where(drop_mask, torch.zeros_like(cond), cond)

    pred = model(x_t, t, cond)
    return F.mse_loss(pred, target)


def _predict_velocity(
    model: nn.Module,
    x_t: torch.Tensor,
    t: torch.Tensor,
    cond: torch.Tensor | None,
    cfg_scale: float,
) -> torch.Tensor:
    if cond is None or cfg_scale == 1.0:
        return model(x_t, t, cond)
    v_uncond = model(x_t, t, None)
    v_cond = model(x_t, t, cond)
    return v_uncond + cfg_scale * (v_cond - v_uncond)


def sdedit_project(
    model: nn.Module,
    x_target: torch.Tensor,
    t0: float = 0.75,
    steps: int = 3,
    cond: torch.Tensor | None = None,
    cfg_scale: float = 1.0,
    high_pass_beta: float = 0.0,
    high_pass_sigma: float = 2.0,
    classifier: Callable[[torch.Tensor], torch.Tensor] | None = None,
    gamma_path: float = 0.0,
    clamp_output: bool = True,
) -> torch.Tensor:
    """Project target radiographs onto the source manifold in 2-4 Euler ODE steps."""
    b = x_target.shape[0]
    eps = torch.randn_like(x_target)
    x_t = t0 * x_target + (1.0 - t0) * eps
    dt = (1.0 - t0) / steps

    ref_logits = None
    if classifier is not None and gamma_path > 0.0:
        with torch.no_grad():
            ref_logits = classifier(x_target).detach()

    hp_target = x_target - gaussian_low_pass(x_target, high_pass_sigma) if high_pass_beta > 0.0 else None

    for k in range(steps):
        t_val = t0 + k * dt
        t = torch.full((b,), t_val, device=x_target.device, dtype=x_target.dtype)

        if classifier is not None and gamma_path > 0.0 and ref_logits is not None:
            with torch.enable_grad():
                x_req = x_t.detach().requires_grad_(True)
                v = _predict_velocity(model, x_req, t, cond, cfg_scale)
                x1_hat = x_req + (1.0 - t_val) * v
                loss = F.mse_loss(classifier(x1_hat).float(), ref_logits.float())
                grad = torch.autograd.grad(loss, x_req)[0]
            v = v.detach() - gamma_path * grad.detach()
        else:
            with torch.no_grad():
                v = _predict_velocity(model, x_t, t, cond, cfg_scale)

        if hp_target is not None:
            x1_hat = x_t + (1.0 - t_val) * v
            lp_hat = gaussian_low_pass(x1_hat, high_pass_sigma)
            hp_hat = x1_hat - lp_hat
            x1_anch = lp_hat + high_pass_beta * hp_target + (1.0 - high_pass_beta) * hp_hat
            v = (x1_anch - x_t) / max(1.0 - t_val, 1e-4)

        x_t = x_t + dt * v

    return x_t.clamp(-1.0, 1.0) if clamp_output else x_t


@torch.no_grad()
def counterfactual_edit(
    model: nn.Module,
    x: torch.Tensor,
    cond_source: torch.Tensor,
    cond_target: torch.Tensor,
    t_inv: float = 0.75,
    steps: int = 8,
    cfg_scale: float = 1.5,
    clamp_output: bool = True,
) -> torch.Tensor:
    """Counterfactual edit via deterministic ODE inversion (1 -> t_inv) and forward ODE (t_inv -> 1)."""
    b = x.shape[0]
    dt = (1.0 - t_inv) / steps
    x_t = x.clone()

    # Abduction: integrate backward from t=1 to t_inv under source conditioning
    for k in range(steps):
        t_val = 1.0 - k * dt
        t = torch.full((b,), t_val, device=x.device, dtype=x.dtype)
        v = _predict_velocity(model, x_t, t, cond_source, cfg_scale)
        x_t = x_t - dt * v

    # Action + Prediction: integrate forward from t_inv to t=1 under target conditioning
    for k in range(steps):
        t_val = t_inv + k * dt
        t = torch.full((b,), t_val, device=x.device, dtype=x.dtype)
        v = _predict_velocity(model, x_t, t, cond_target, cfg_scale)
        x_t = x_t + dt * v

    return x_t.clamp(-1.0, 1.0) if clamp_output else x_t
