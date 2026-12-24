"""Tests for the full-input nonlinear pre-projection GBTD variant."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "m2_cifar100"))

from fa_ffn import GBTDFFN  # noqa: E402


def test_preproj_shapes_and_params():
    torch.manual_seed(0)
    dim, pre_dim = 8, 12
    m = GBTDFFN(
        dim=dim,
        pre_dim=pre_dim,
        num_blocks=2,
        btd_blocks=2,
        btd_ranks=(2, 3, 2),
        act="gelu",
        mlp_width=4,
        shared_vpq=True,
        core_init="diag",
        out_bias=True,
    )
    x = torch.randn(2, 3, dim)
    out = m.forward_delta(x)
    assert m.gbtd.out_bias is not None and m.gbtd.out_bias.shape == (dim,)
    assert out.shape == (2, 3, dim)
    assert m.pre is not None
    assert m.gbtd.dim == pre_dim
    assert m.gbtd.out_dim == dim
    assert m.gbtd.ctx_dim == dim
    assert m.gbtd.block_size == 6
    assert m.gbtd.out_block_size == 4

    # pre projection + GBTD with dim=pre_dim, out_dim=dim; V projects ctx=dim
    expected = (dim * pre_dim + pre_dim) + (
        2 * (6 * 4 + 4)
        + 2 * (4 * 2 + dim * 3 + 2 * 4)
        + 2 * 2 * 2 * 3 * 2
        + dim
    )
    assert sum(p.numel() for p in m.parameters()) == expected, (
        sum(p.numel() for p in m.parameters()),
        expected,
    )

    m.zero_grad()
    m.forward_delta(x).pow(2).sum().backward()
    assert m.pre.weight.grad is not None
    assert m.pre.weight.grad.abs().sum().item() > 0
    assert m.gbtd.out_bias.grad is not None
    assert m.gbtd.out_bias.grad.abs().sum().item() > 0
    print("  GBTD pre-projection shape/parameter/gradient OK")


def test_kernel_path_parity():
    if not torch.cuda.is_available():
        print("  CUDA unavailable; skipping pre-proj kernel parity")
        return
    from mpg.ops.gbtd import GroupedBTDContext

    kw = dict(
        dim=512,
        out_dim=192,
        ctx_dim=192,
        out_bias=True,
        num_blocks=4,
        btd_blocks=6,
        btd_ranks=(16, 17, 16),
        act="gelu",
        mlp_width=48,
        shared_vpq=True,
        core_init="diag",
    )
    torch.manual_seed(0)
    ref = GroupedBTDContext(**kw).cuda()
    ker = GroupedBTDContext(**kw, btd_kernel=True).cuda()
    ker.load_state_dict(ref.state_dict())
    x = torch.randn(2, 3, 512, device="cuda")
    ctx = torch.randn(2, 3, 192, device="cuda")
    yr = ref.forward_delta(x, ctx_input=ctx)
    yk = ker.forward_delta(x, ctx_input=ctx)
    assert yr.shape == yk.shape == (2, 3, 192)
    assert (yr - yk).abs().max().item() < 1e-5
    ref.zero_grad()
    ker.zero_grad()
    ref.forward_delta(x, ctx_input=ctx).square().mean().backward()
    ker.forward_delta(x, ctx_input=ctx).square().mean().backward()
    for (name, p), (_, q) in zip(ref.named_parameters(), ker.named_parameters()):
        assert p.grad is not None and q.grad is not None, name
        assert (p.grad - q.grad).abs().max().item() < 1e-4, name
    print("  GBTD pre-projection kernel parity OK")


def main():
    test_preproj_shapes_and_params()
    test_kernel_path_parity()
    print("GBTD pre-projection tests: OK")


if __name__ == "__main__":
    main()
