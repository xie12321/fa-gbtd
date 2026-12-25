"""NoPE gated MLA attention, derived from the smol-kimi-k3 reference.

Keys and values are generated from a low-rank latent; the output gate is
full-rank.  There is intentionally no RoPE or absolute position embedding.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GatedMLAConfig


class GatedMLA(nn.Module):
    """NoPE global attention with low-rank cached K/V and a full-rank gate."""

    def __init__(self, config: GatedMLAConfig) -> None:
        super().__init__()
        d = config.hidden_size
        latent = config.mla_latent_size
        self.hidden_size = d
        self.num_heads = config.num_heads
        self.head_size = config.head_size
        self.q_proj = nn.Linear(d, d, bias=False)
        self.kv_down = nn.Linear(d, latent, bias=False)
        self.k_up = nn.Linear(latent, d, bias=False)
        self.v_up = nn.Linear(latent, d, bias=False)
        self.gate_proj = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        for projection in (self.q_proj, self.k_up, self.v_up):
            projection.weight._muon_heads = config.num_heads  # type: ignore[attr-defined]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        latent = self.kv_down(x)
        q = self.q_proj(x).view(
            b, t, self.num_heads, self.head_size
        ).transpose(1, 2)
        k = self.k_up(latent).view(
            b, t, self.num_heads, self.head_size
        ).transpose(1, 2)
        v = self.v_up(latent).view(
            b, t, self.num_heads, self.head_size
        ).transpose(1, 2)
        # There is deliberately no RoPE or absolute position embedding.
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(b, t, -1)
        return self.out_proj(torch.sigmoid(self.gate_proj(x)) * out)

    def step(
        self,
        x: torch.Tensor,
        cache: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cache = {} if cache is None else cache
        b = x.size(0)
        latent = self.kv_down(x)
        q = self.q_proj(x).view(
            b, 1, self.num_heads, self.head_size
        ).transpose(1, 2)
        k = self.k_up(latent).view(
            b, 1, self.num_heads, self.head_size
        ).transpose(1, 2)
        v = self.v_up(latent).view(
            b, 1, self.num_heads, self.head_size
        ).transpose(1, 2)
        previous_keys = cache.get("keys")
        previous_values = cache.get("values")
        all_keys = k if previous_keys is None else torch.cat(
            (previous_keys, k), dim=2
        )
        all_values = (
            v if previous_values is None else torch.cat(
                (previous_values, v), dim=2
            )
        )
        scores = torch.matmul(q, all_keys.transpose(-2, -1)) / math.sqrt(
            self.head_size
        )
        out = torch.matmul(scores.softmax(dim=-1), all_values)
        out = out.transpose(1, 2).contiguous().view(b, 1, -1)
        out = self.out_proj(torch.sigmoid(self.gate_proj(x)) * out)
        return out, {"keys": all_keys, "values": all_values}
