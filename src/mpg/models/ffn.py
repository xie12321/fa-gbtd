"""FA-GBTD FFN adapter for the MPG generator."""

from __future__ import annotations

import torch.nn as nn

from mpg.ops.gbtd import GroupedBTDContext

from .config import FAGBTDConfig


class FAGBTD(nn.Module):
    """Feature-Attention GBTD FFN.  Returns the FFN delta, not a residual sum."""

    def __init__(self, config: FAGBTDConfig) -> None:
        super().__init__()
        dim = config.hidden_size
        self.pre_dim = int(config.pre_dim) if config.pre_dim > 0 else None
        if self.pre_dim is not None:
            if config.act not in ("gelu", "silu", "relu"):
                raise ValueError("pre-projection requires act in gelu/silu/relu")
            self.pre = nn.Linear(dim, self.pre_dim, bias=True)
            self.pre_act = {
                "gelu": nn.GELU(),
                "silu": nn.SiLU(),
                "relu": nn.ReLU(),
            }[config.act]
        else:
            self.pre = None
            self.pre_act = None

        self.gbtd = GroupedBTDContext(
            dim=self.pre_dim if self.pre_dim is not None else dim,
            out_dim=dim,
            ctx_dim=dim,
            num_blocks=config.num_blocks,
            btd_blocks=config.btd_blocks,
            btd_ranks=config.btd_ranks,
            act=config.act,
            mlp_layers=1,
            mlp_width=config.mlp_width,
            shared_vpq=config.shared_vpq,
            core_init=config.core_init,
            out_bias=config.out_bias,
            btd_kernel=config.btd_kernel,
        )

    def forward_delta(self, x):
        orig_dtype = x.dtype
        y = x
        if self.pre is not None:
            assert self.pre_act is not None
            y = self.pre_act(self.pre(y))
        return self.gbtd.forward_delta(y, ctx_input=x).to(orig_dtype)

    def forward(self, x):
        return self.forward_delta(x)
