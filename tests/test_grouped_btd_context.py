import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mpg.ops.gbtd import GroupedBTDContext  # noqa: E402

DTYPE = torch.float32


def _make(
    dim=8,
    num_blocks=2,
    btd_blocks=2,
    btd_ranks=(3, 2, 5),
    mlp_width=6,
    mlp_layers=1,
    mlp_hidden=None,
    post_sum_linear=False,
    vector_gate=False,
    shared_vpq=False,
    xv_act=None,
    xv_proj_dim=None,
    core_init="diag",
    core_seed=None,
    out_dim=None,
    ctx_dim=None,
    out_bias=False,
):
    return GroupedBTDContext(
        dim=dim,
        num_blocks=num_blocks,
        btd_blocks=btd_blocks,
        btd_ranks=btd_ranks,
        act="gelu",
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
        out_dim=out_dim,
        ctx_dim=ctx_dim,
        out_bias=out_bias,
    ).to(DTYPE)


def naive_btd_forward(x, mod, ctx_input=None):
    b, t, c = x.shape
    if ctx_input is None:
        ctx_input = x
    n = mod.num_blocks
    m = mod.block_size
    out_m = mod.out_block_size
    xf = x.reshape(-1, c)
    ctxf = ctx_input.reshape(-1, ctx_input.shape[-1])
    xb = xf.reshape(-1, n, m)
    h = torch.einsum("bnm,nmk->bnk", xb, mod.mlp1_weight) + mod.mlp1_bias
    h = mod.act(h)
    if mod.mlp_layers == 2:
        h = torch.einsum("bnk,nkm->bnm", h, mod.mlp2_weight) + mod.mlp2_bias
        h = mod.act(h)
    if mod.xv_proj_dim is not None:
        g = mod.act(
            torch.einsum("bc,ncd->bnd", ctxf, mod.xv_weight) + mod.xv_bias
        )
    else:
        g = None
    z = torch.zeros(b * t, n, out_m, dtype=x.dtype)
    for i in range(n):
        for bb in range(mod.btd_blocks):
            if mod.shared_vpq:
                p = mod.btd_h[bb]
                v = mod.btd_x[bb]
                q = mod.btd_out[bb]
            else:
                p = mod.btd_h[i, bb]
                v = mod.btd_x[i, bb]
                q = mod.btd_out[i, bb]
            gc = mod.btd_core[i, bb]
            a = torch.einsum("tk,kp->tp", h[:, i, :], p)
            if g is not None:
                ctx = torch.einsum("tc,cr->tr", g[:, i, :], v)
            else:
                ctx = torch.einsum("tc,cr->tr", ctxf, v)
            if mod.xv_act is not None:
                ctx = mod.xv_act(ctx)
            prod = a.unsqueeze(-1) * ctx.unsqueeze(-2)
            u = torch.einsum("tpq,pqd->td", prod, gc)
            assert q.shape[-1] == out_m
            z[:, i, :] = z[:, i, :] + torch.einsum("td,dm->tm", u, q)
    y = z.reshape(b * t, mod.out_dim)
    if mod.post_sum_linear:
        y = y @ mod.post_sum_weight + mod.post_sum_bias
    if mod.vector_gate:
        y = torch.nn.functional.silu(xf @ mod.gate_weight) * y
    if mod.out_bias is not None:
        y = y + mod.out_bias
    return y.reshape(b, t, mod.out_dim)


def test_parity_and_shapes():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8, dtype=DTYPE)
    for shared in (False, True):
        for ranks, B in (((3, 2, 5), 2), ((2, 2, 2), 3)):
            for core_init in ("diag", "normal", "orth_tucker"):
                m = _make(
                    btd_blocks=B,
                    btd_ranks=ranks,
                    shared_vpq=shared,
                    core_init=core_init,
                    core_seed=(
                        17 if core_init in ("normal", "orth_tucker") else None
                    ),
                )
                ref = naive_btd_forward(x, m)
                out = m.forward_delta(x)
                err = (ref - out).abs().max().item()
                assert err < 1e-6, (shared, ranks, B, core_init, err)
                assert out.shape == x.shape
                assert m.btd_core.shape == (2, B, *ranks)
                # inherited forward adds residual
                assert torch.allclose(m(x), x + out, atol=1e-6)
    print("  full BTD parity/shape/residual OK")


def test_parameter_counts():
    m = _make(
        dim=8, num_blocks=2, btd_blocks=2, btd_ranks=(3, 2, 5),
        mlp_width=6, shared_vpq=False,
    )
    n, w, c, msz = 2, 6, 8, 4
    rp, rv, rq, B = 3, 2, 5, 2
    expected = (
        n * (msz * w + w)
        + n * B * (w * rp + c * rv + rq * msz)
        + n * B * rp * rv * rq
    )
    assert sum(p.numel() for p in m.parameters()) == expected, (
        sum(p.numel() for p in m.parameters()), expected
    )
    ms = _make(
        dim=8, num_blocks=2, btd_blocks=2, btd_ranks=(3, 2, 5),
        mlp_width=6, shared_vpq=True,
    )
    expected_s = (
        n * (msz * w + w)
        + B * (w * rp + c * rv + rq * msz)
        + n * B * rp * rv * rq
    )
    assert sum(p.numel() for p in ms.parameters()) == expected_s
    print("  full BTD parameter counts OK")


def test_diag_and_normal_init():
    m = _make(btd_ranks=(3, 2, 5), btd_blocks=2, core_init="diag")
    core = m.btd_core
    mask = torch.zeros_like(core, dtype=torch.bool)
    k = min(3, 2, 5)
    idx = torch.arange(k)
    mask[:, :, idx, idx, idx] = True
    assert core[~mask].abs().max().item() == 0.0
    assert torch.equal(core[mask], torch.ones_like(core[mask]))
    # unequal ranks: only min-rank matching diagonal entries are populated.
    assert core[0, 0, 2, :, :].abs().max().item() == 0.0

    a = _make(
        btd_ranks=(3, 2, 5), btd_blocks=2, shared_vpq=False,
        core_init="normal", core_seed=777,
    )
    b = _make(
        btd_ranks=(3, 2, 5), btd_blocks=2, shared_vpq=True,
        core_init="normal", core_seed=777,
    )
    assert torch.equal(a.btd_core, b.btd_core)
    assert not torch.equal(
        a.btd_core,
        _make(
            btd_ranks=(3, 2, 5), btd_blocks=2, shared_vpq=True,
            core_init="normal", core_seed=778,
        ).btd_core,
    )
    # Dense normal core energy matches diagonal total energy on average
    # (this specific draw should be close, not exact).
    expected_energy = a.num_blocks * a.btd_blocks * k
    got = a.btd_core.square().sum().item()
    assert 0.5 * expected_energy < got < 1.5 * expected_energy
    print("  full BTD diag/normal init & matched core seed OK")


def test_orth_tucker_init():
    ranks = (3, 2, 4)
    m = _make(
        btd_ranks=ranks, btd_blocks=2, shared_vpq=False,
        core_init="orth_tucker", core_seed=777,
    )
    scale2_q = 1.0 / 3.0
    for i in range(m.num_blocks):
        for bb in range(m.btd_blocks):
            p = m.btd_h[i, bb]
            v = m.btd_x[i, bb]
            q = m.btd_out[i, bb]
            scale2_p = p.shape[0] / (3.0 * p.shape[1])
            scale2_v = v.shape[0] / (3.0 * v.shape[1])
            assert torch.allclose(p.t() @ p, scale2_p * torch.eye(ranks[0]), atol=1e-5)
            assert torch.allclose(v.t() @ v, scale2_v * torch.eye(ranks[1]), atol=1e-5)
            assert torch.allclose(q @ q.t(), scale2_q * torch.eye(ranks[2]), atol=1e-5)
            core = m.btd_core[i, bb]
            assert torch.linalg.matrix_rank(core.reshape(ranks[0], -1)) == ranks[0]
            assert torch.linalg.matrix_rank(core.reshape(ranks[1], -1)) == ranks[1]
            assert torch.linalg.matrix_rank(core.reshape(ranks[2], -1)) == ranks[2]
            # unlike diag, no unmatched rank slice is zero
            assert core[:, 1, :].abs().sum().item() > 0.0
            assert core[:, :, 3].abs().sum().item() > 0.0
            assert core[2, :, :].abs().sum().item() > 0.0
    # core_seed matches cores across shared/independent variants
    a = _make(
        btd_ranks=ranks, btd_blocks=2, shared_vpq=False,
        core_init="orth_tucker", core_seed=777,
    )
    b = _make(
        btd_ranks=ranks, btd_blocks=2, shared_vpq=True,
        core_init="orth_tucker", core_seed=777,
    )
    assert torch.equal(a.btd_core, b.btd_core)
    assert not torch.equal(
        a.btd_core,
        _make(
            btd_ranks=ranks, btd_blocks=2, shared_vpq=True,
            core_init="orth_tucker", core_seed=778,
        ).btd_core,
    )
    print("  full BTD orth_tucker orthonormal factors/scrambled core OK")


def test_xv_and_mlp_variants():
    torch.manual_seed(1)
    x = torch.randn(2, 3, 8, dtype=DTYPE)
    configs = [
        dict(
            btd_ranks=(2, 3, 4), btd_blocks=2,
            xv_act="gelu", xv_proj_dim=5,
        ),
        dict(
            btd_ranks=(2, 3, 4), btd_blocks=2,
            mlp_layers=2, mlp_hidden=5, mlp_width=None,
        ),
        dict(
            btd_ranks=(2, 3, 4), btd_blocks=2,
            post_sum_linear=True,
        ),
        dict(
            btd_ranks=(2, 3, 4), btd_blocks=2,
            vector_gate=True,
        ),
    ]
    for kw in configs:
        m = _make(**kw)
        err = (naive_btd_forward(x, m) - m.forward_delta(x)).abs().max().item()
        assert err < 1e-6, (kw, err)
    print("  full BTD xv/mlp variants parity OK")


def test_out_dim_parity():
    torch.manual_seed(3)
    x = torch.randn(2, 3, 12, dtype=DTYPE)
    for shared in (False, True):
        for out_dim in (8, 12):
            m = _make(
                dim=12,
                num_blocks=2,
                out_dim=out_dim,
                btd_blocks=2,
                btd_ranks=(3, 2, 4),
                mlp_width=5,
                shared_vpq=shared,
                core_init="normal",
                core_seed=11,
            )
            ref = naive_btd_forward(x, m)
            out = m.forward_delta(x)
            err = (ref - out).abs().max().item()
            assert err < 1e-6, (shared, out_dim, err)
            assert out.shape == (2, 3, out_dim)
            assert torch.allclose(naive_btd_forward(x, m), ref, atol=0)
    # validation: output blocks must divide the output dimension
    try:
        _make(dim=12, num_blocks=2, out_dim=11)
    except ValueError:
        pass
    else:
        raise AssertionError("expected out_dim validation error")

    # separate V-side context input dimension
    ctx = torch.randn(2, 3, 8, dtype=DTYPE)
    m = _make(
        dim=12,
        num_blocks=2,
        out_dim=8,
        ctx_dim=8,
        btd_blocks=2,
        btd_ranks=(3, 2, 4),
        mlp_width=5,
        shared_vpq=True,
        core_init="normal",
        core_seed=12,
    )
    ref = naive_btd_forward(x, m, ctx_input=ctx)
    out = m.forward_delta(x, ctx_input=ctx)
    err = (ref - out).abs().max().item()
    assert err < 1e-6, err
    try:
        m.forward_delta(x)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ctx_input requirement error")

    # output bias is added after the direct-sum reshape
    m = _make(
        dim=12,
        num_blocks=2,
        out_dim=8,
        btd_blocks=2,
        btd_ranks=(3, 2, 4),
        mlp_width=5,
        shared_vpq=True,
        out_bias=True,
        core_init="normal",
        core_seed=13,
    )
    assert m.out_bias is not None and m.out_bias.shape == (8,)
    assert torch.equal(m.out_bias, torch.zeros(8, dtype=DTYPE))
    ref = naive_btd_forward(x, m)
    out = m.forward_delta(x)
    assert (ref - out).abs().max().item() < 1e-6
    print("  full BTD separate out_dim/context parity/shape OK")


def test_gradients():
    torch.manual_seed(2)
    x = torch.randn(2, 3, 8, dtype=DTYPE)
    for shared in (False, True):
        m = _make(
            btd_ranks=(3, 2, 5), btd_blocks=2, shared_vpq=shared,
            core_init="normal", core_seed=3,
        )
        m.zero_grad()
        m.forward_delta(x).pow(2).sum().backward()
        for name, p in m.named_parameters():
            assert p.grad is not None, name
            assert torch.isfinite(p.grad).all(), name
            assert p.grad.abs().sum().item() > 0, name
    print("  full BTD finite/nonzero gradients OK")


def test_validation():
    bad = [
        dict(dim=0, num_blocks=2),
        dict(dim=8, num_blocks=0),
        dict(dim=7, num_blocks=2),
        dict(dim=8, num_blocks=2, btd_blocks=0),
        dict(dim=8, num_blocks=2, btd_blocks=-1),
        dict(dim=8, num_blocks=2, btd_ranks=(3, 2)),
        dict(dim=8, num_blocks=2, btd_ranks=(3, 0, 5)),
        dict(dim=8, num_blocks=2, btd_ranks=3),
        dict(dim=8, num_blocks=2, core_init="bad"),
        dict(dim=8, num_blocks=2, core_seed=1),
        dict(dim=8, num_blocks=2, post_sum_linear=True, vector_gate=True),
        dict(
            dim=8, num_blocks=2, shared_vpq=True, xv_proj_dim=5,
        ),
        dict(dim=8, num_blocks=2, mlp_layers=3),
        dict(
            dim=8, num_blocks=2, mlp_layers=1, mlp_hidden=5,
        ),
        dict(
            dim=8, num_blocks=2, mlp_layers=2, mlp_width=5,
        ),
    ]
    for kw in bad:
        try:
            GroupedBTDContext(**kw)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError("expected validation error: %r" % (kw,))
    print("  full BTD validation errors OK")


def main():
    print("Full BTD tests:")
    test_parity_and_shapes()
    test_parameter_counts()
    test_diag_and_normal_init()
    test_orth_tucker_init()
    test_xv_and_mlp_variants()
    test_out_dim_parity()
    test_gradients()
    test_validation()
    print("Full BTD tests: OK")


if __name__ == "__main__":
    main()
