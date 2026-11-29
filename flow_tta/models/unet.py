"""Compact 224x224 pixel-space U-Net with optional FiLM/AdaGN acquisition conditioning."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Embed scalar timesteps t in [0, 1] into sinusoidal features of size `dim`."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb.to(dtype=t.dtype)


class ResBlock(nn.Module):
    """Residual block with GroupNorm, SiLU, and FiLM (scale-shift) time/cond modulation."""

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb_proj(F.silu(emb)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    """Lightweight single-head/multi-head spatial self-attention at low-res feature maps."""

    def __init__(self, channels: int, num_heads: int = 4, groups: int = 8) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(min(groups, channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).view(b, 3, self.num_heads, c // self.num_heads, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q = q.transpose(-1, -2)  # (B, H, HW, D)
        k = k.transpose(-1, -2)
        v = v.transpose(-1, -2)
        attn = F.scaled_dot_product_attention(q, k, v)
        out = attn.transpose(-1, -2).contiguous().view(b, c, h, w)
        return x + self.proj(out)


class UNet2D(nn.Module):
    """224x224 pixel-space U-Net for Rectified Flow with optional FiLM conditioning.

    When `cond_dims` is provided, each discrete attribute uses index `0` as the
    learned null token so `cond=None` runs identically to an unconditional model.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        channel_mults: Sequence[int] = (1, 2, 4, 4),
        attn_resolutions: Sequence[int] = (28, 14),
        cond_dims: Sequence[int] | None = None,
        input_size: int = 224,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.cond_dims = tuple(cond_dims) if cond_dims is not None else None
        emb_dim = base_channels * 4

        self.time_mlp = nn.Sequential(
            nn.Linear(base_channels, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        if self.cond_dims is not None:
            self.cond_embeds = nn.ModuleList([nn.Embedding(n, emb_dim) for n in self.cond_dims])
            self.cond_mlp = nn.Sequential(nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        else:
            self.cond_embeds = None
            self.cond_mlp = None

        self.in_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        # Downsampling path
        self.down_blocks = nn.ModuleList()
        self.down_attns = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        ch = base_channels
        res = input_size
        skip_channels: list[int] = [ch]
        for idx, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            self.down_blocks.append(
                nn.ModuleList([ResBlock(ch, out_ch, emb_dim), ResBlock(out_ch, out_ch, emb_dim)])
            )
            ch = out_ch
            self.down_attns.append(SelfAttention2d(ch) if res in attn_resolutions else nn.Identity())
            skip_channels.append(ch)
            if idx < len(channel_mults) - 1:
                self.down_samples.append(nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1))
                res //= 2
            else:
                self.down_samples.append(nn.Identity())

        # Bottleneck
        self.mid_block1 = ResBlock(ch, ch, emb_dim)
        self.mid_attn = SelfAttention2d(ch)
        self.mid_block2 = ResBlock(ch, ch, emb_dim)

        # Upsampling path
        self.up_samples = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        self.up_attns = nn.ModuleList()
        for idx, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult
            skip_ch = skip_channels.pop()
            self.up_blocks.append(
                nn.ModuleList([ResBlock(ch + skip_ch, out_ch, emb_dim), ResBlock(out_ch, out_ch, emb_dim)])
            )
            ch = out_ch
            self.up_attns.append(SelfAttention2d(ch) if res in attn_resolutions else nn.Identity())
            if idx > 0:
                self.up_samples.append(nn.Upsample(scale_factor=2, mode="nearest"))
                res *= 2
            else:
                self.up_samples.append(nn.Identity())

        out_in_ch = ch + skip_channels.pop()
        self.out_norm = nn.GroupNorm(min(8, out_in_ch), out_in_ch)
        self.out_conv = nn.Conv2d(out_in_ch, in_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def _build_emb(self, t: torch.Tensor, cond: torch.Tensor | None, batch_size: int) -> torch.Tensor:
        emb = self.time_mlp(sinusoidal_time_embedding(t, self.base_channels))
        if self.cond_embeds is not None and self.cond_mlp is not None:
            if cond is None:
                cond = torch.zeros((batch_size, len(self.cond_embeds)), dtype=torch.long, device=t.device)
            c_emb = sum(embed(cond[:, i]) for i, embed in enumerate(self.cond_embeds))
            emb = emb + self.cond_mlp(c_emb.to(dtype=emb.dtype))
        return emb

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        if t.ndim == 0:
            t = t.expand(x.shape[0])
        emb = self._build_emb(t, cond, x.shape[0])

        h = self.in_conv(x)
        skips: list[torch.Tensor] = [h]
        for (res1, res2), attn, down in zip(self.down_blocks, self.down_attns, self.down_samples):
            h = res1(h, emb)
            h = res2(h, emb)
            h = attn(h)
            skips.append(h)
            h = down(h)

        h = self.mid_block1(h, emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, emb)

        for (res1, res2), attn, up in zip(self.up_blocks, self.up_attns, self.up_samples):
            h = torch.cat([h, skips.pop()], dim=1)
            h = res1(h, emb)
            h = res2(h, emb)
            h = attn(h)
            h = up(h)

        h = torch.cat([h, skips.pop()], dim=1)
        return self.out_conv(F.silu(self.out_norm(h)))
