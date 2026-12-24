"""Fused Triton core contraction for the shared-PVQ BTD path.

The reference forward materializes

    prod[t, g, b, p, v] = a[t, g, b, p] * ctx[t, b, v]

before contracting it with ``core[g, b, p, v, q]``.  At the widths used in
the CIFAR-100 runs this temporary is the dominant memory traffic.  These
kernels compute the contraction directly and provide the three backward
contractions (dA, dctx, dCore) in the same fused form.

Only the shared-PVQ layout is supported here:

    a:    [N, G, B, rP]     (group-specific, block-specific P projection)
    ctx:  [N, B, rV]        (shared across groups)
    core: [G, B, rP, rV, rQ]
    u:    [N, G, B, rQ]
"""

import torch
import triton
import triton.language as tl


def _next_pow2(n):
    return 1 << (int(n) - 1).bit_length()


def _block_size(rank):
    return max(16, _next_pow2(rank))


@triton.jit
def _btd_core_fwd_kernel(
    a_ptr, ctx_ptr, core_ptr, u_ptr,
    N,
    G: tl.constexpr, B: tl.constexpr,
    RP: tl.constexpr, RV: tl.constexpr, RQ: tl.constexpr,
    BT: tl.constexpr, BP: tl.constexpr, BQ: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_gb = tl.program_id(1)
    g = pid_gb // B
    b = pid_gb - g * B

    t = pid_t * BT + tl.arange(0, BT)
    mt = t < N
    p = tl.arange(0, BP)
    mp = p < RP
    q = tl.arange(0, BQ)
    mq = q < RQ

    a_off = (t[:, None] * (G * B) + g * B + b) * RP + p[None, :]
    a = tl.load(a_ptr + a_off, mask=mt[:, None] & mp[None, :], other=0.0)

    acc = tl.zeros((BT, BQ), dtype=tl.float32)
    core_gb = (g * B + b) * RP * RV * RQ
    for v in range(RV):
        ctx_off = (t * (B * RV) + b * RV) + v
        cv = tl.load(ctx_ptr + ctx_off, mask=mt, other=0.0).to(tl.float32)
        g_off = (
            core_gb
            + (p[:, None] * RV + v) * RQ
            + q[None, :]
        )
        gv = tl.load(
            core_ptr + g_off,
            mask=mp[:, None] & mq[None, :],
            other=0.0,
        )
        acc += tl.dot(a, gv, allow_tf32=False) * cv[:, None]

    u_off = (t[:, None] * (G * B) + g * B + b) * RQ + q[None, :]
    tl.store(
        u_ptr + u_off,
        acc.to(u_ptr.dtype.element_ty),
        mask=mt[:, None] & mq[None, :],
    )


@triton.jit
def _btd_core_bwd_da_kernel(
    ctx_ptr, du_ptr, core_ptr, da_ptr,
    N,
    G: tl.constexpr, B: tl.constexpr,
    RP: tl.constexpr, RV: tl.constexpr, RQ: tl.constexpr,
    BT: tl.constexpr, BP: tl.constexpr, BQ: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_gb = tl.program_id(1)
    g = pid_gb // B
    b = pid_gb - g * B

    t = pid_t * BT + tl.arange(0, BT)
    mt = t < N
    p = tl.arange(0, BP)
    mp = p < RP
    q = tl.arange(0, BQ)
    mq = q < RQ

    du_off = (t[:, None] * (G * B) + g * B + b) * RQ + q[None, :]
    du = tl.load(du_ptr + du_off, mask=mt[:, None] & mq[None, :], other=0.0)

    acc = tl.zeros((BT, BP), dtype=tl.float32)
    core_gb = (g * B + b) * RP * RV * RQ
    for v in range(RV):
        cv = tl.load(
            ctx_ptr + (t * (B * RV) + b * RV + v),
            mask=mt,
            other=0.0,
        ).to(tl.float32)
        g_off = (
            core_gb
            + (p[:, None] * RV + v) * RQ
            + q[None, :]
        )
        gv = tl.load(
            core_ptr + g_off,
            mask=mp[:, None] & mq[None, :],
            other=0.0,
        )
        # [BT, rP] = du[BT, rQ] @ G[p, v, q]^T
        acc += tl.dot(du, tl.trans(gv), allow_tf32=False) * cv[:, None]

    da_off = (t[:, None] * (G * B) + g * B + b) * RP + p[None, :]
    tl.store(
        da_ptr + da_off,
        acc.to(da_ptr.dtype.element_ty),
        mask=mt[:, None] & mp[None, :],
    )


@triton.jit
def _btd_core_bwd_dctx_v4_kernel(
    a_ptr, du_ptr, core_ptr, dctx_ptr,
    N,
    G: tl.constexpr, B: tl.constexpr,
    RP: tl.constexpr, RV: tl.constexpr, RQ: tl.constexpr,
    BT: tl.constexpr, BP: tl.constexpr, BQ: tl.constexpr,
):
    """dctx variant: 4 v ranks per program, reusing a/du loads."""
    v0 = tl.program_id(2) * 4
    pid_t = tl.program_id(0)
    b = tl.program_id(1)

    t = pid_t * BT + tl.arange(0, BT)
    mt = t < N
    p = tl.arange(0, BP)
    mp = p < RP
    q = tl.arange(0, BQ)
    mq = q < RQ

    dc0 = tl.zeros((BT,), dtype=tl.float32)
    dc1 = tl.zeros((BT,), dtype=tl.float32)
    dc2 = tl.zeros((BT,), dtype=tl.float32)
    dc3 = tl.zeros((BT,), dtype=tl.float32)
    for g in range(G):
        a_off = (t[:, None] * (G * B) + g * B + b) * RP + p[None, :]
        a = tl.load(
            a_ptr + a_off,
            mask=mt[:, None] & mp[None, :],
            other=0.0,
        )
        du_off = (t[:, None] * (G * B) + g * B + b) * RQ + q[None, :]
        du = tl.load(
            du_ptr + du_off,
            mask=mt[:, None] & mq[None, :],
            other=0.0,
        )
        core_gb = (g * B + b) * RP * RV * RQ
        for k in tl.static_range(4):
            vk = v0 + k
            gv = tl.load(
                core_ptr + core_gb + (p[:, None] * RV + vk) * RQ + q[None, :],
                mask=mp[:, None] & mq[None, :] & (vk < RV),
                other=0.0,
            )
            h = tl.dot(du, tl.trans(gv), allow_tf32=False)
            dcv = tl.sum(h * a.to(tl.float32), axis=1)
            if k == 0:
                dc0 += dcv
            elif k == 1:
                dc1 += dcv
            elif k == 2:
                dc2 += dcv
            else:
                dc3 += dcv
    for k in tl.static_range(4):
        vk = v0 + k
        dcv = dc0 if k == 0 else dc1 if k == 1 else dc2 if k == 2 else dc3
        tl.store(
            dctx_ptr + (t * (B * RV) + b * RV + vk),
            dcv.to(dctx_ptr.dtype.element_ty),
            mask=mt & (vk < RV),
        )


@triton.jit
def _btd_core_bwd_dg_v_kernel(
    a_ptr, ctx_ptr, du_ptr, dg_ptr,
    N,
    G: tl.constexpr, B: tl.constexpr,
    RP: tl.constexpr, RV: tl.constexpr, RQ: tl.constexpr,
    BT: tl.constexpr, BP: tl.constexpr, BQ: tl.constexpr,
    V0: tl.constexpr,
):
    """dCore: one program per (g, b, v), all q in one dot; no rV padding."""
    v = V0 + tl.program_id(0)
    pid_gb = tl.program_id(1)
    g = pid_gb // B
    b = pid_gb - g * B

    p = tl.arange(0, BP)
    mp = p < RP
    q = tl.arange(0, BQ)
    mq = q < RQ

    acc = tl.zeros((BP, BQ), dtype=tl.float32)
    for t0 in range(0, N, BT):
        t = t0 + tl.arange(0, BT)
        mt = t < N
        a_off = (t[:, None] * (G * B) + g * B + b) * RP + p[None, :]
        a = tl.load(
            a_ptr + a_off,
            mask=mt[:, None] & mp[None, :],
            other=0.0,
        )
        cv = tl.load(
            ctx_ptr + (t * (B * RV) + b * RV + v),
            mask=mt,
            other=0.0,
        )
        du_off = (t[:, None] * (G * B) + g * B + b) * RQ + q[None, :]
        du = tl.load(
            du_ptr + du_off,
            mask=mt[:, None] & mq[None, :],
            other=0.0,
        )
        acc += tl.dot(tl.trans(a), cv[:, None] * du, allow_tf32=False)

    base = (g * B + b) * RP * RV * RQ
    off = base + (p[:, None] * RV + v) * RQ + q[None, :]
    tl.store(
        dg_ptr + off,
        acc.to(dg_ptr.dtype.element_ty),
        mask=mp[:, None] & mq[None, :],
    )


class _BTDCoreContraction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, feat, core):
        a = a.contiguous()
        feat = feat.contiguous()
        core = core.contiguous()
        N, G, B, RP = a.shape
        RV = feat.shape[-1]
        RQ = core.shape[-1]
        BT = 64
        BP = _block_size(RP)
        BQ = _block_size(RQ)
        u = torch.empty(
            (N, G, B, RQ), device=a.device, dtype=a.dtype
        )
        grid = (triton.cdiv(N, BT), G * B)
        _btd_core_fwd_kernel[grid](
            a, feat, core, u,
            N, G, B, RP, RV, RQ,
            BT, BP, BQ,
            num_warps=4,
            num_stages=1,
        )
        ctx.save_for_backward(a, feat, core)
        return u

    @staticmethod
    def backward(ctx, grad_out):
        a, feat, core = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        N, G, B, RP = a.shape
        RV = feat.shape[-1]
        RQ = core.shape[-1]
        BT = 64
        BP = _block_size(RP)
        BQ = _block_size(RQ)

        da = torch.empty_like(a)
        dfeat = torch.empty_like(feat)
        dcore = torch.empty_like(core)

        grid_da = (triton.cdiv(N, BT), G * B)
        _btd_core_bwd_da_kernel[grid_da](
            feat, grad_out, core, da,
            N, G, B, RP, RV, RQ,
            BT, BP, BQ,
            num_warps=4,
            num_stages=1,
        )
        # dctx: 4 v ranks per program, wider token tile; fewer a/du reloads.
        BT_DC = 128
        grid_dc = (triton.cdiv(N, BT_DC), B, triton.cdiv(RV, 4))
        _btd_core_bwd_dctx_v4_kernel[grid_dc](
            a, grad_out, core, dfeat,
            N, G, B, RP, RV, RQ,
            BT_DC, BP, BQ,
            num_warps=4,
            num_stages=1,
        )
        # dCore: one program per (g, b, v), all q in one dot.  This avoids
        # padding rV up to a power of two (2x wasted work for rV != 16).
        grid_dg = (RV, G * B)
        _btd_core_bwd_dg_v_kernel[grid_dg](
            a, feat, grad_out, dcore,
            N, G, B, RP, RV, RQ,
            BT, BP, BQ, 0,
            num_warps=4,
            num_stages=1,
        )
        return da, dfeat, dcore


def btd_core_contract(a, feat, core):
    """Contract shared-PVQ BTD tensors without materializing ``prod``.

    Under autocast the surrounding einsums produce fp16 ``a``/``ctx`` while
    raw module parameters (including core) may still be fp32.  PyTorch's
    autocast einsum casts such operands to fp16 before contracting, so match
    that by using a's dtype for the fused contraction.
    """
    dtype = a.dtype
    if feat.dtype != dtype:
        feat = feat.to(dtype)
    if core.dtype != dtype:
        core = core.to(dtype)
    return _BTDCoreContraction.apply(a, feat, core)
