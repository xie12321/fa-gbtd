"""Forward/backward parity checks for the fused shared-PVQ BTD kernel."""

import torch

from mpg.ops.gbtd_kernel import btd_core_contract


def _ref(a, feat, core):
    prod = a.unsqueeze(-1) * feat.unsqueeze(1).unsqueeze(-2)
    return torch.einsum("tngpq,ngpqd->tngd", prod, core)


def _check(dtype, ranks=(16, 17, 16)):
    torch.manual_seed(0)
    N, G, B = 64, 2, 2
    RP, RV, RQ = ranks
    a = torch.randn(N, G, B, RP, device="cuda", dtype=dtype)
    feat = torch.randn(N, B, RV, device="cuda", dtype=dtype)
    core = torch.randn(G, B, RP, RV, RQ, device="cuda", dtype=dtype) * 0.1
    go = torch.randn(N, G, B, RQ, device="cuda", dtype=dtype) * 0.1

    a.requires_grad_(True)
    feat.requires_grad_(True)
    core.requires_grad_(True)
    u = btd_core_contract(a, feat, core)
    ga, gf, gc = torch.autograd.grad(u, [a, feat, core], grad_outputs=go)

    ar = a.detach().requires_grad_(True)
    fr = feat.detach().requires_grad_(True)
    cr = core.detach().requires_grad_(True)
    ur = _ref(ar, fr, cr)
    gra, grf, grc = torch.autograd.grad(ur, [ar, fr, cr], grad_outputs=go)

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert (u - ur).abs().max().item() < tol
    for x, r in ((ga, gra), (gf, grf), (gc, grc)):
        assert (x - r).abs().max().item() < tol
    if dtype == torch.float32:
        for x, r in ((u, ur), (ga, gra), (gf, grf), (gc, grc)):
            assert ((x - r).norm() / r.norm()).item() < 1e-5
    print("  %s btd_core_contract parity OK" % dtype)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("CUDA unavailable; skipping btd kernel test")
    else:
        _check(torch.float32)
        _check(torch.float16)
        _check(torch.float16, ranks=(16, 17, 17))
