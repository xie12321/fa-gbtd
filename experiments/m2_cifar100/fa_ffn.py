"""FFN adapters for the current FA-GBTD CIFAR-100 experiments.

The transformer block computes ``x + drop_path(mlp(norm2(x)))``, so each
adapter returns only the FFN delta.  Only the current FA-GBTD operator and the
SwiGLU baseline are kept in this release.
"""

import torch.nn as nn

from mpg.ops.gbtd import GroupedBTDContext


class SwiGLUFFN(nn.Module):
    """SwiGLU FFN used as the parameter-matched baseline.

    ``hidden_dim`` defaults to floor(8 * dim / 3), the parameter-matched
    hidden width for a 4*C GELU FFN.  Returns only the delta; the transformer
    block adds the residual.
    """

    def __init__(self, dim, hidden_dim=None, bias=False):
        super().__init__()
        if hidden_dim is None or hidden_dim <= 0:
            hidden_dim = (8 * dim) // 3
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=bias)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=bias)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x):
        return self.down_proj(
            nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
        )


class GBTDFFN(nn.Module):
    """FA-GBTD FFN adapter with optional input pre-projection."""

    def __init__(
        self,
        dim,
        num_blocks=4,
        btd_blocks=4,
        btd_ranks=(4, 4, 4),
        act="gelu",
        mlp_layers=1,
        mlp_hidden=None,
        mlp_width=None,
        post_sum_linear=False,
        vector_gate=False,
        shared_vpq=False,
        xv_act=None,
        xv_proj_dim=None,
        core_init="diag",
        core_seed=None,
        btd_kernel=False,
        pre_dim=None,
        out_bias=False,
    ):
        super().__init__()
        if pre_dim is not None and int(pre_dim) <= 0:
            raise ValueError("pre_dim must be positive when provided")
        if pre_dim is not None and act not in ("gelu", "silu", "relu"):
            raise ValueError("pre_dim requires act in ('gelu', 'silu', 'relu')")
        self.pre_dim = int(pre_dim) if pre_dim is not None else None
        if self.pre_dim is not None:
            self.pre = nn.Linear(dim, self.pre_dim, bias=True)
            self.pre_act = {
                "gelu": nn.GELU(),
                "silu": nn.SiLU(),
                "relu": nn.ReLU(),
            }[act]
        else:
            self.pre = None
            self.pre_act = None
        self.gbtd = GroupedBTDContext(
            dim=self.pre_dim if self.pre_dim is not None else dim,
            out_dim=dim if self.pre_dim is not None else None,
            ctx_dim=dim if self.pre_dim is not None else None,
            num_blocks=num_blocks,
            btd_blocks=btd_blocks,
            btd_ranks=btd_ranks,
            act=act,
            mlp_layers=mlp_layers,
            mlp_hidden=mlp_hidden,
            mlp_width=mlp_width,
            post_sum_linear=post_sum_linear,
            vector_gate=vector_gate,
            shared_vpq=shared_vpq,
            xv_act=xv_act,
            xv_proj_dim=xv_proj_dim,
            core_init=core_init,
            core_seed=core_seed,
            btd_kernel=btd_kernel,
            out_bias=out_bias,
        )

    def forward_delta(self, x):
        orig_dtype = x.dtype
        y = x
        if self.pre is not None:
            y = self.pre_act(self.pre(y))
        return self.gbtd.forward_delta(y, ctx_input=x).to(orig_dtype)

    def forward(self, x):
        return self.forward_delta(x)
