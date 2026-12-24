"""Full BTD GBCT entry: Grouped Bilinear Tensor Decomposition.

This is the rank-decoupled successor of :class:`GroupedBilinearContext`.
It removes the old CP ``rank``/``R`` argument and the coupled ``r = R / B``
rule.  For group ``i`` and block ``b``:

    G_{i,b} in R^{r_P x r_V x r_Q}
    P_b     in R^{w x r_P}
    V_b     in R^{C x r_V}
    Q_b     in R^{r_Q x m}
    z_i     = sum_b G_{i,b} x_1 (h_i P_b) x_2 (x V_b) x_3 Q_b

where ``h_i = MLP_i(x_i)``, ``x_i in R^{C/n}`` and ``m = C/n``.  The three
mode ranks ``(r_P, r_V, r_Q)`` are independent; the number of BTD blocks
``B`` is also independent.  CP is the special point of B blocks with
``(r_P, r_V, r_Q) = (1, 1, 1)`` and scalar cores.

With ``shared_vpq=True`` the P/V/Q factors are shared across the groups
(layers remain independent), while every group keeps its own core
``G_{i,b}``.  Otherwise all factors are per group, as in the original
independent GBCT.

Core initialization:
  * ``diag``: generalized CP-like diagonal start, ``G[a,a,a] = 1`` for
    ``a < min(r_P, r_V, r_Q)`` and zero elsewhere.  When the three ranks
    differ, the extra mode directions start with zero core coupling but are
    trainable.  For equal ranks this is the old BTD diagonal identity.
  * ``normal``: dense zero-mean Gaussian with
    ``std = sqrt(k / (r_P * r_V * r_Q))``, ``k = min(r_P, r_V, r_Q)``,
    matching the total core energy of the diagonal start.  If
    ``core_seed`` is provided, the whole core tensor is drawn from a private
    CPU generator (see ``btd_core_seed``), making independent and shared
    variants with the same block ranks bitwise identical in their cores.
  * ``orth_tucker``: orthogonal-factor Tucker initialization.  Every P/V/Q
    block factor is orthonormalized (columns for P/V, rows for Q, with the
    Kaiming scale preserved) and its full-rank dense Tucker core is drawn
    Gaussian with the same energy matching as ``normal``.  Unlike the
    rectangular ``diag`` start, no rank direction above the minimum rank is
    left with zero initial coupling.  ``core_seed`` controls the dense core
    exactly as in the ``normal`` branch.

Restrictions inherited from the BTD path: no shared nonlinear context and
no multi-head shared-VPQ form.  ``xv_proj_dim`` is incompatible with
``shared_vpq`` because it is an independent per-group context projection.
"""

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_ACTS = {"silu": F.silu, "gelu": F.gelu, "relu": F.relu}


def _weight_as(w: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Cast a parameter only when the input dtype differs (e.g. autocast)."""
    return w if w.dtype == ref.dtype else w.to(ref.dtype)


def _orthonormal_columns_(matrix: torch.Tensor, scale: float) -> None:
    """Make columns semi-orthogonal in place, then apply ``scale``."""
    with torch.no_grad():
        if matrix.shape[0] >= matrix.shape[1]:
            q, _ = torch.linalg.qr(matrix, mode="reduced")
            matrix.copy_(q * scale)
        else:
            matrix.copy_(
                matrix
                / matrix.norm(dim=0, keepdim=True).clamp_min(1e-12)
                * scale
            )


def _orthonormal_rows_(matrix: torch.Tensor, scale: float) -> None:
    """Make rows semi-orthogonal in place, then apply ``scale``."""
    with torch.no_grad():
        if matrix.shape[1] >= matrix.shape[0]:
            q, _ = torch.linalg.qr(matrix.t(), mode="reduced")
            matrix.copy_(q.t() * scale)
        else:
            matrix.copy_(
                matrix
                / matrix.norm(dim=1, keepdim=True).clamp_min(1e-12)
                * scale
            )


class GroupedBTDContext(nn.Module):
    """Grouped MLP + full BTD bilinear map with independent mode ranks.

    The BTD formulation defines all parameters and the forward path; it is
    self-contained and does not use the retired CP ``rank``/``R`` API.
    """

    def __init__(
        self,
        dim: int,
        num_blocks: int,
        btd_blocks: int = 4,
        btd_ranks: Sequence[int] = (4, 4, 4),
        act: str = "gelu",
        mlp_layers: int = 1,
        mlp_hidden: Optional[int] = None,
        mlp_width: Optional[int] = None,
        post_sum_linear: bool = False,
        vector_gate: bool = False,
        shared_vpq: bool = False,
        xv_act: Optional[str] = None,
        xv_proj_dim: Optional[int] = None,
        core_init: str = "diag",
        core_seed: Optional[int] = None,
        btd_kernel: bool = False,
        out_dim: Optional[int] = None,
        ctx_dim: Optional[int] = None,
        out_bias: bool = False,
    ):
        # Do not call the legacy constructor: it requires the retired rank.
        nn.Module.__init__(self)

        if dim <= 0:
            raise ValueError("dim must be positive")
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if dim % num_blocks != 0:
            raise ValueError(
                "dim %d must be divisible by num_blocks %d"
                % (dim, num_blocks)
            )
        if out_dim is None:
            out_dim = dim
        if out_dim <= 0:
            raise ValueError("out_dim must be positive")
        if out_dim % num_blocks != 0:
            raise ValueError(
                "out_dim %d must be divisible by num_blocks %d"
                % (out_dim, num_blocks)
            )
        if ctx_dim is None:
            ctx_dim = dim
        if ctx_dim <= 0:
            raise ValueError("ctx_dim must be positive")

        if isinstance(btd_blocks, bool) or not isinstance(btd_blocks, int):
            raise ValueError("btd_blocks must be a positive integer")
        if btd_blocks <= 0:
            raise ValueError("btd_blocks must be positive")
        if (
            not isinstance(btd_ranks, (tuple, list))
            or len(btd_ranks) != 3
            or any(isinstance(x, bool) for x in btd_ranks)
        ):
            raise ValueError(
                "btd_ranks must be a 3-tuple (r_P, r_V, r_Q)"
            )
        ranks = tuple(int(x) for x in btd_ranks)
        if any(r <= 0 for r in ranks):
            raise ValueError("all btd_ranks must be positive")
        r_p, r_v, r_q = ranks

        if act not in _ACTS:
            raise ValueError("act must be one of %s" % sorted(_ACTS))
        if xv_act in ("", "none"):
            xv_act = None
        if xv_act is not None and xv_act not in _ACTS:
            raise ValueError(
                "xv_act must be one of %s or None" % sorted(_ACTS)
            )
        if xv_proj_dim in (None, 0):
            xv_proj_dim = None
        if xv_proj_dim is not None:
            if xv_proj_dim <= 0:
                raise ValueError("xv_proj_dim must be positive")
            if shared_vpq:
                raise ValueError(
                    "xv_proj_dim is independent per group and requires "
                    "shared_vpq=False"
                )
        if mlp_layers not in (1, 2):
            raise ValueError("mlp_layers must be 1 or 2")
        if post_sum_linear and vector_gate:
            raise ValueError(
                "post_sum_linear and vector_gate are mutually exclusive"
            )
        if core_init not in ("diag", "normal", "orth_tucker"):
            raise ValueError(
                "core_init must be 'diag', 'normal' or 'orth_tucker'"
            )
        if core_seed is not None and core_init not in ("normal", "orth_tucker"):
            raise ValueError(
                "core_seed requires core_init in ('normal', 'orth_tucker')"
            )
        if btd_kernel and not shared_vpq:
            raise ValueError(
                "btd_kernel requires shared_vpq=True (fused kernel path)"
            )

        block_size = dim // num_blocks
        out_block_size = out_dim // num_blocks
        hidden_size = 0
        if mlp_layers == 1:
            if mlp_hidden not in (None, 0):
                raise ValueError(
                    "mlp_hidden is only used when mlp_layers == 2"
                )
            mlp_hidden = None
            if mlp_width in (None, 0):
                mlp_width = block_size
            if mlp_width <= 0:
                raise ValueError("mlp_width must be positive")
        else:
            if mlp_width not in (None, 0):
                raise ValueError(
                    "mlp_width is only used when mlp_layers == 1"
                )
            mlp_width = None
            if mlp_hidden in (None, 0):
                mlp_hidden = 2 * block_size
            if mlp_hidden <= 0:
                raise ValueError("mlp_hidden must be positive")
            hidden_size = mlp_hidden

        self.dim = dim
        self.out_dim = int(out_dim)
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.out_block_size = out_block_size
        self.act_name = act
        self.act = _ACTS[act]
        self.mlp_layers = mlp_layers
        self.mlp_hidden = mlp_hidden if mlp_layers == 2 else None
        self.mlp_width = mlp_width if mlp_layers == 1 else None
        self.post_sum_linear = post_sum_linear
        self.vector_gate = vector_gate
        self.out_bias_enabled = bool(out_bias)
        self.shared_vpq = shared_vpq
        self.xv_act_name = xv_act
        self.xv_act = _ACTS[xv_act] if xv_act is not None else None
        self.xv_proj_dim = xv_proj_dim
        self.ctx_dim = int(ctx_dim)
        self.v_input_dim = (
            xv_proj_dim if xv_proj_dim is not None else self.ctx_dim
        )
        self.btd_blocks = btd_blocks
        self.btd_ranks = ranks
        self.btd_rank_p = r_p
        self.btd_rank_v = r_v
        self.btd_rank_q = r_q
        self.core_init = core_init
        self.core_seed = core_seed
        self.btd_kernel = bool(btd_kernel)

        # Grouped MLP (same contract as the original entry).
        if mlp_layers == 1:
            assert mlp_width is not None
            first_out = int(mlp_width)
            p_input = int(mlp_width)
        else:
            first_out = int(hidden_size)
            p_input = int(block_size)
        self.mlp1_weight = nn.Parameter(
            torch.empty(num_blocks, block_size, first_out)
        )
        self.mlp1_bias = nn.Parameter(torch.empty(num_blocks, first_out))
        if mlp_layers == 2:
            self.mlp2_weight = nn.Parameter(
                torch.empty(num_blocks, hidden_size, block_size)
            )
            self.mlp2_bias = nn.Parameter(torch.empty(num_blocks, block_size))
        else:
            self.register_parameter("mlp2_weight", None)
            self.register_parameter("mlp2_bias", None)

        if self.xv_proj_dim is not None:
            self.xv_weight = nn.Parameter(
                torch.empty(num_blocks, self.ctx_dim, self.xv_proj_dim)
            )
            self.xv_bias = nn.Parameter(
                torch.empty(num_blocks, self.xv_proj_dim)
            )
        else:
            self.register_parameter("xv_weight", None)
            self.register_parameter("xv_bias", None)

        # Full BTD factors: B blocks, independent mode ranks.
        if shared_vpq:
            self.btd_h = nn.Parameter(
                torch.empty(btd_blocks, p_input, r_p)
            )
            self.btd_x = nn.Parameter(
                torch.empty(btd_blocks, self.v_input_dim, r_v)
            )
            self.btd_out = nn.Parameter(
                torch.empty(btd_blocks, r_q, out_block_size)
            )
        else:
            self.btd_h = nn.Parameter(
                torch.empty(num_blocks, btd_blocks, p_input, r_p)
            )
            self.btd_x = nn.Parameter(
                torch.empty(num_blocks, btd_blocks, self.v_input_dim, r_v)
            )
            self.btd_out = nn.Parameter(
                torch.empty(num_blocks, btd_blocks, r_q, out_block_size)
            )
        self.btd_core = nn.Parameter(
            torch.empty(num_blocks, btd_blocks, r_p, r_v, r_q)
        )

        if post_sum_linear:
            self.post_sum_weight = nn.Parameter(torch.empty(out_dim, out_dim))
            self.post_sum_bias = nn.Parameter(torch.empty(out_dim))
        else:
            self.register_parameter("post_sum_weight", None)
            self.register_parameter("post_sum_bias", None)
        if vector_gate:
            self.gate_weight = nn.Parameter(torch.empty(dim, out_dim))
        else:
            self.register_parameter("gate_weight", None)
        if out_bias:
            self.out_bias = nn.Parameter(torch.zeros(out_dim))
        else:
            self.register_parameter("out_bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for i in range(self.num_blocks):
            nn.init.kaiming_uniform_(self.mlp1_weight[i], a=math.sqrt(5))
        nn.init.zeros_(self.mlp1_bias)
        if self.mlp_layers == 2:
            for i in range(self.num_blocks):
                nn.init.kaiming_uniform_(
                    self.mlp2_weight[i], a=math.sqrt(5)
                )
            nn.init.zeros_(self.mlp2_bias)
        if self.xv_proj_dim is not None:
            for i in range(self.num_blocks):
                nn.init.kaiming_uniform_(self.xv_weight[i], a=math.sqrt(5))
            nn.init.zeros_(self.xv_bias)

        r_p, r_v, r_q = self.btd_ranks
        if self.shared_vpq:
            for bb in range(self.btd_blocks):
                nn.init.kaiming_uniform_(self.btd_h[bb], a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.btd_x[bb], a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.btd_out[bb], a=math.sqrt(5))
        else:
            for i in range(self.num_blocks):
                for bb in range(self.btd_blocks):
                    nn.init.kaiming_uniform_(
                        self.btd_h[i, bb], a=math.sqrt(5)
                    )
                    nn.init.kaiming_uniform_(
                        self.btd_x[i, bb], a=math.sqrt(5)
                    )
                    nn.init.kaiming_uniform_(
                        self.btd_out[i, bb], a=math.sqrt(5)
                    )

        if self.core_init == "diag":
            k = min(self.btd_ranks)
            idx = torch.arange(k, device=self.btd_core.device)
            for i in range(self.num_blocks):
                for bb in range(self.btd_blocks):
                    nn.init.zeros_(self.btd_core[i, bb])
                    with torch.no_grad():
                        self.btd_core[i, bb, idx, idx, idx] = 1.0
        else:
            k = min(self.btd_ranks)
            std = math.sqrt(
                float(k) / float(r_p * r_v * r_q)
            )
            if self.core_seed is not None:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(int(self.core_seed))
                values = torch.empty(
                    self.btd_core.shape,
                    dtype=self.btd_core.dtype,
                    device="cpu",
                )
                values.normal_(0.0, std, generator=gen)
                with torch.no_grad():
                    self.btd_core.copy_(
                        values.to(device=self.btd_core.device)
                    )
            else:
                for i in range(self.num_blocks):
                    for bb in range(self.btd_blocks):
                        nn.init.normal_(
                            self.btd_core[i, bb], mean=0.0, std=std
                        )
            if self.core_init == "orth_tucker":
                # Preserve the expected Kaiming-uniform (a=sqrt(5)) column/row
                # norms after orthonormalizing.  For a 2-D parameter whose
                # column direction is the rank axis, fan_in is the rank size,
                # so ||P_col||^2 = w/(3 r_P) and ||V_col||^2 = C/(3 r_V).
                p_scale = math.sqrt(
                    float(self.btd_h.shape[-2])
                    / (3.0 * float(self.btd_h.shape[-1]))
                )
                v_scale = math.sqrt(
                    float(self.btd_x.shape[-2])
                    / (3.0 * float(self.btd_x.shape[-1]))
                )
                q_scale = 1.0 / math.sqrt(3.0)
                if self.shared_vpq:
                    for bb in range(self.btd_blocks):
                        _orthonormal_columns_(self.btd_h[bb], p_scale)
                        _orthonormal_columns_(self.btd_x[bb], v_scale)
                        _orthonormal_rows_(self.btd_out[bb], q_scale)
                else:
                    for i in range(self.num_blocks):
                        for bb in range(self.btd_blocks):
                            _orthonormal_columns_(self.btd_h[i, bb], p_scale)
                            _orthonormal_columns_(self.btd_x[i, bb], v_scale)
                            _orthonormal_rows_(self.btd_out[i, bb], q_scale)

        if self.post_sum_linear:
            nn.init.eye_(self.post_sum_weight)
            nn.init.zeros_(self.post_sum_bias)
        if self.vector_gate:
            nn.init.kaiming_uniform_(self.gate_weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, C] -> [B, T, C] (operator with residual)."""
        return x + self.forward_delta(x)

    def forward_delta(
        self, x: torch.Tensor, ctx_input: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """x: [B, T, dim] -> delta y: [B, T, out_dim].

        ``ctx_input`` supplies the V-side context when the context input
        dimension differs from the GBTD hidden input dimension.
        """
        if x.dim() != 3:
            raise ValueError("expected [B, T, C], got %s" % (tuple(x.shape),))
        b, t, c = x.shape
        if c != self.dim:
            raise ValueError(
                "channel dim %d != module dim %d" % (c, self.dim)
            )
        if ctx_input is None:
            if self.ctx_dim != self.dim:
                raise ValueError(
                    "ctx_input is required when ctx_dim != dim"
                )
            ctx_x = x
        else:
            if ctx_input.dim() != 3:
                raise ValueError(
                    "expected ctx_input [B, T, ctx_dim], got %s"
                    % (tuple(ctx_input.shape),)
                )
            if ctx_input.shape[:2] != (b, t):
                raise ValueError(
                    "ctx_input batch/seq %s != input %s"
                    % (tuple(ctx_input.shape[:2]), (b, t))
                )
            if ctx_input.shape[-1] != self.ctx_dim:
                raise ValueError(
                    "ctx_input dim %d != ctx_dim %d"
                    % (ctx_input.shape[-1], self.ctx_dim)
                )
            ctx_x = ctx_input

        n = self.num_blocks
        m = self.block_size
        xf = x.reshape(b * t, c)
        ctxf = ctx_x.reshape(b * t, self.ctx_dim)
        xb = xf.reshape(-1, n, m)

        w1 = _weight_as(self.mlp1_weight, xf)
        b1 = _weight_as(self.mlp1_bias, xf)
        h = torch.einsum("bnm,nmk->bnk", xb, w1) + b1
        h = self.act(h)
        if self.mlp_layers == 2:
            w2 = _weight_as(self.mlp2_weight, xf)
            b2 = _weight_as(self.mlp2_bias, xf)
            h = torch.einsum("bnk,nkm->bnm", h, w2) + b2
            h = self.act(h)

        if self.xv_proj_dim is not None:
            wx = _weight_as(self.xv_weight, ctxf)
            bx = _weight_as(self.xv_bias, ctxf)
            g = self.act(
                torch.einsum("bc,ncd->bnd", ctxf, wx) + bx
            )
        else:
            g = None

        p = _weight_as(self.btd_h, xf)
        v = _weight_as(self.btd_x, xf)
        q = _weight_as(self.btd_out, xf)
        core = _weight_as(self.btd_core, xf)

        if self.shared_vpq:
            # a: [BT, n, B, r_P]; ctx: [BT, 1, B, r_V]
            a = torch.einsum("tnk,gkp->tngp", h, p)
            ctx = torch.einsum("tc,gcq->tgq", ctxf, v)
            if self.xv_act is not None:
                ctx = self.xv_act(ctx)
            if self.btd_kernel:
                if not a.is_cuda:
                    raise RuntimeError(
                        "btd_kernel requires CUDA tensors"
                    )
                from mpg.ops.gbtd_kernel import btd_core_contract
                u = btd_core_contract(a, ctx, core)
            else:
                ctx = ctx.unsqueeze(1)
                prod = a.unsqueeze(-1) * ctx.unsqueeze(-2)
                u = torch.einsum("tngpq,ngpqd->tngd", prod, core)
            z = torch.einsum("tngd,gdm->tnm", u, q)
        else:
            # a: [BT, n, B, r_P]; ctx: [BT, n, B, r_V]
            a = torch.einsum("tnk,ngkp->tngp", h, p)
            if g is not None:
                ctx = torch.einsum("tnc,ngcq->tngq", g, v)
            else:
                ctx = torch.einsum("tc,ngcq->tngq", ctxf, v)
            if self.xv_act is not None:
                ctx = self.xv_act(ctx)
            prod = a.unsqueeze(-1) * ctx.unsqueeze(-2)
            u = torch.einsum("tngpq,ngpqd->tngd", prod, core)
            z = torch.einsum("tngd,ngdm->tnm", u, q)

        y = z.reshape(b * t, self.out_dim)
        if self.post_sum_linear:
            wo = _weight_as(self.post_sum_weight, xf)
            bo = _weight_as(self.post_sum_bias, xf)
            y = y @ wo + bo
        if self.vector_gate:
            gw = _weight_as(self.gate_weight, xf)
            gate = torch.nn.functional.silu(xf @ gw)
            y = gate * y
        if self.out_bias is not None:
            y = y + _weight_as(self.out_bias, y)
        return y.reshape(b, t, self.out_dim)

    # ``forward`` (x + forward_delta(x)) is inherited from the legacy entry.
