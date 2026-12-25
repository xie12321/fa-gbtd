"""Kimi Delta Attention (KDA), derived from the smol-kimi-k3 reference.

The CUDA training path uses FLA's chunkwise KDA kernel when available.  The
auditable recurrent delta-rule form is kept as the CPU fallback and as the
single-token decode path.  No position embedding or RoPE is used.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import KDAConfig

try:
    from fla.ops.kda import chunk_kda
except ImportError:  # CPU-only development remains supported.
    chunk_kda = None


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        normalized = x_float * torch.rsqrt(
            x_float.square().mean(dim=-1, keepdim=True) + self.eps
        )
        return normalized.to(x.dtype) * self.weight


class CausalDepthwiseConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            groups=channels,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = F.pad(x, (self.kernel_size - 1, 0))
        return self.conv(x).transpose(1, 2)

    def step(
        self,
        x: torch.Tensor,
        cache: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply one causal convolution step to x shaped [B, 1, D]."""
        b, _, d = x.shape
        if cache is None:
            cache = x.new_zeros(b, self.kernel_size - 1, d)
        window = torch.cat((cache, x), dim=1)
        output = F.conv1d(
            window.transpose(1, 2),
            self.conv.weight,
            groups=d,
        ).transpose(1, 2)
        return output, window[:, 1:]


class KimiDeltaAttention(nn.Module):
    """Readable recurrent form of KDA, with a causal short convolution.

    CUDA training uses FLA's chunkwise Triton kernel when available.  The
    exact recurrent delta rule remains as the auditable CPU fallback.
    """

    def __init__(self, config: KDAConfig) -> None:
        super().__init__()
        d = config.hidden_size
        self.hidden_size = d
        self.num_heads = config.num_heads
        self.head_size = config.head_size
        self.gmin = config.gmin

        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.q_conv = CausalDepthwiseConv1d(d, config.short_conv_kernel)
        self.k_conv = CausalDepthwiseConv1d(d, config.short_conv_kernel)
        self.v_conv = CausalDepthwiseConv1d(d, config.short_conv_kernel)
        self.beta_proj = nn.Linear(d, config.num_heads, bias=True)
        self.alpha_down = nn.Linear(d, config.decay_rank, bias=False)
        self.alpha_up = nn.Linear(config.decay_rank, d, bias=True)
        self.alpha_log_scale = nn.Parameter(torch.zeros(config.num_heads))
        self.gate_proj = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.head_norm_weight = nn.Parameter(
            torch.ones(config.num_heads, config.head_size)
        )

        # Used by the optimizer to apply Newton-Schulz per attention head.
        for projection in (self.q_proj, self.k_proj, self.v_proj):
            projection.weight._muon_heads = config.num_heads  # type: ignore[attr-defined]

    def _shape_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.num_heads, self.head_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = F.silu(self.q_conv(self.q_proj(x)))
        k = F.silu(self.k_conv(self.k_proj(x)))
        v = F.silu(self.v_conv(self.v_proj(x)))
        q = self._shape_heads(q)
        k = self._shape_heads(k)
        v = self._shape_heads(v)

        beta_logits = self.beta_proj(x)
        z = self._shape_heads(self.alpha_up(self.alpha_down(x)))

        if x.is_cuda and chunk_kda is not None:
            # Chunkwise form referenced by K3 report section 5.1.2.
            out, _ = chunk_kda(
                q,
                k,
                v,
                z,
                beta_logits,
                scale=1.0,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                safe_gate=True,
                lower_bound=self.gmin,
                A_log=self.alpha_log_scale,
            )
        else:
            q = F.normalize(q, dim=-1)
            k = F.normalize(k, dim=-1)
            beta = torch.sigmoid(beta_logits)
            scale = self.alpha_log_scale.exp().view(1, 1, self.num_heads, 1)
            log_decay = self.gmin * torch.sigmoid(scale * z)
            alpha = log_decay.exp()

            # FP32 recurrence protects the delta state from long products.
            q_float, k_float, v_float = q.float(), k.float(), v.float()
            beta_float, alpha_float = beta.float(), alpha.float()
            b, t, h, p = q.shape
            state = torch.zeros(
                b, h, p, p, device=x.device, dtype=torch.float32
            )
            outputs: list[torch.Tensor] = []
            for position in range(t):
                state = state * alpha_float[:, position].unsqueeze(-1)
                key = k_float[:, position]
                value = v_float[:, position]
                prediction = torch.einsum("bhd,bhdv->bhv", key, state)
                error = value - prediction
                write = (
                    beta_float[:, position, :, None, None]
                    * key.unsqueeze(-1)
                    * error.unsqueeze(-2)
                )
                state = state + write
                outputs.append(
                    torch.einsum("bhdv,bhd->bhv", state, q_float[:, position])
                )
            out = torch.stack(outputs, dim=1)

        b, t, h, p = out.shape
        out = out * torch.rsqrt(
            out.square().mean(dim=-1, keepdim=True) + 1e-6
        )
        out = out * self.head_norm_weight
        out = out.reshape(b, t, h * p).to(x.dtype)
        out = torch.sigmoid(self.gate_proj(x)) * out
        return self.out_proj(out)

    def step(
        self,
        x: torch.Tensor,
        cache: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Single-token recurrent decode with convolution and KDA state caches."""
        cache = {} if cache is None else cache
        q, q_conv = self.q_conv.step(self.q_proj(x), cache.get("q_conv"))
        k, k_conv = self.k_conv.step(self.k_proj(x), cache.get("k_conv"))
        v, v_conv = self.v_conv.step(self.v_proj(x), cache.get("v_conv"))
        q = F.normalize(self._shape_heads(F.silu(q)), dim=-1)
        k = F.normalize(self._shape_heads(F.silu(k)), dim=-1)
        v = self._shape_heads(F.silu(v))

        beta = torch.sigmoid(self.beta_proj(x)).float()[:, 0]
        z = self._shape_heads(self.alpha_up(self.alpha_down(x)))
        scale = self.alpha_log_scale.exp().view(1, 1, self.num_heads, 1)
        alpha = (self.gmin * torch.sigmoid(scale * z)).exp().float()[:, 0]
        q_float = q.float()[:, 0]
        k_float = k.float()[:, 0]
        v_float = v.float()[:, 0]

        state = cache.get("state")
        if state is None:
            b = x.size(0)
            state = torch.zeros(
                b,
                self.num_heads,
                self.head_size,
                self.head_size,
                device=x.device,
                dtype=torch.float32,
            )
        state = state * alpha.unsqueeze(-1)
        prediction = torch.einsum("bhd,bhdv->bhv", k_float, state)
        state = state + (
            beta[:, :, None, None]
            * k_float.unsqueeze(-1)
            * (v_float - prediction).unsqueeze(-2)
        )
        out = torch.einsum("bhdv,bhd->bhv", state, q_float)
        out = out * torch.rsqrt(
            out.square().mean(dim=-1, keepdim=True) + 1e-6
        )
        out = out * self.head_norm_weight
        out = out.reshape(x.size(0), 1, -1).to(x.dtype)
        out = self.out_proj(torch.sigmoid(self.gate_proj(x)) * out)
        return out, {
            "q_conv": q_conv,
            "k_conv": k_conv,
            "v_conv": v_conv,
            "state": state,
        }
