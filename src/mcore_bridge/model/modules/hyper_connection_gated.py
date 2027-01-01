# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import torch
import torch.nn.functional as F
from megatron.core.extensions.transformer_engine import TELinear
from torch import nn
from typing import Tuple

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAVE_TRITON = False


def _use_hc_fused_kernel() -> bool:
    return _HAVE_TRITON and os.environ.get('QWEN4_HC_FUSED', '1') not in ('0', 'false', 'False')


def _use_hc_v2_kernel() -> bool:
    return _use_hc_fused_kernel() and os.environ.get('MCORE_BRIDGE_HC_V2', '1') not in ('0', 'false', 'False')


if _HAVE_TRITON:

    @triton.jit(do_not_specialize=['N'])
    def _grouped_rmsnorm_fwd_kernel(
        X,
        W,
        Y,
        INV_RMS,
        stride_xn,
        stride_xg,
        stride_yn,
        stride_yg,
        N,
        G,
        eps,
        BLOCK_G: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        if n >= N:
            return
        offs_d = tl.arange(0, BLOCK_G)
        mask = offs_d < G
        x_val = tl.load(X + n * stride_xn + g * stride_xg + offs_d, mask=mask, other=0.0)
        xf = x_val.to(tl.float32)
        w = tl.load(W + g * G + offs_d, mask=mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(xf * xf, axis=0) / G + eps)
        y = (xf * inv_rms) * (1.0 + w)
        tl.store(INV_RMS + n * tl.num_programs(1) + g, inv_rms)
        tl.store(Y + n * stride_yn + g * stride_yg + offs_d, y.to(x_val.dtype), mask=mask)

    @triton.jit(do_not_specialize=['N'])
    def _grouped_rmsnorm_bwd_kernel(
        X,
        W,
        DY,
        INV_RMS,
        DX,
        PARTIAL_DW,
        stride_xn,
        stride_xg,
        stride_dyn,
        stride_dyg,
        stride_dxn,
        stride_dxg,
        N,
        HC_COUNT,
        G,
        NUM_BLOCKS,
        BLOCK_G: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_G)
        mask = offs_d < G
        w = tl.load(W + g * G + offs_d, mask=mask, other=0.0).to(tl.float32)
        one_plus_w = 1.0 + w
        dw_acc = tl.zeros((BLOCK_G, ), dtype=tl.float32)

        chunk = (N + NUM_BLOCKS - 1) // NUM_BLOCKS
        n_start = pid_b * chunk
        n_end = tl.minimum(n_start + chunk, N)
        inv_g = 1.0 / G

        for n in range(n_start, n_end):
            x_val = tl.load(X + n * stride_xn + g * stride_xg + offs_d, mask=mask, other=0.0)
            dy_val = tl.load(DY + n * stride_dyn + g * stride_dyg + offs_d, mask=mask, other=0.0)
            xf = x_val.to(tl.float32)
            dyf = dy_val.to(tl.float32)
            inv_rms = tl.load(INV_RMS + n * HC_COUNT + g)
            u = dyf * one_plus_w
            dot = tl.sum(u * xf, axis=0)
            dx = inv_rms * (u - xf * (inv_rms * inv_rms * dot * inv_g))
            tl.store(DX + n * stride_dxn + g * stride_dxg + offs_d, dx.to(x_val.dtype), mask=mask)
            dw_acc += dyf * (xf * inv_rms)

        tl.store(PARTIAL_DW + (pid_b * HC_COUNT + g) * G + offs_d, dw_acc, mask=mask)

    @triton.jit(do_not_specialize=['N'])
    def _inject_grouped_rmsnorm_fwd_kernel(
        HI,
        SB,
        IW,
        W,
        NEW_HI,
        Y,
        INV_RMS,
        stride_hin,
        stride_hig,
        stride_sbn,
        stride_iwn,
        stride_nhn,
        stride_nhg,
        stride_yn,
        stride_yg,
        N,
        HC_COUNT,
        G,
        eps,
        BLOCK_G: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        if n >= N:
            return
        offs_d = tl.arange(0, BLOCK_G)
        mask = offs_d < G
        hi_val = tl.load(HI + n * stride_hin + g * stride_hig + offs_d, mask=mask, other=0.0)
        sb_val = tl.load(SB + n * stride_sbn + offs_d, mask=mask, other=0.0)
        iw_val = tl.load(IW + n * stride_iwn + g)
        w = tl.load(W + g * G + offs_d, mask=mask, other=0.0).to(tl.float32)

        # Match baseline bf16 injection rounding before FP32 RMSNorm.
        inj = (sb_val.to(tl.float32) * iw_val.to(tl.float32)).to(hi_val.dtype)
        nh_val = (hi_val.to(tl.float32) + inj.to(tl.float32)).to(hi_val.dtype)
        tl.store(NEW_HI + n * stride_nhn + g * stride_nhg + offs_d, nh_val, mask=mask)

        nhf = nh_val.to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(nhf * nhf, axis=0) / G + eps)
        y = (nhf * inv_rms) * (1.0 + w)
        tl.store(INV_RMS + n * HC_COUNT + g, inv_rms)
        tl.store(Y + n * stride_yn + g * stride_yg + offs_d, y.to(hi_val.dtype), mask=mask)

    @triton.jit(do_not_specialize=['N'])
    def _inject_grouped_rmsnorm_bwd_hc4_kernel(
        NEW_HI,
        SB,
        IW,
        W,
        DY,
        DNEW_HI,
        INV_RMS,
        DHI,
        DSB,
        DIW,
        PARTIAL_DW,
        stride_nhn,
        stride_nhg,
        stride_sbn,
        stride_iwn,
        stride_dyn,
        stride_dyg,
        stride_dnhn,
        stride_dnhg,
        stride_dhin,
        stride_dhig,
        stride_dsbn,
        stride_diwn,
        N,
        G,
        NUM_BLOCKS,
        HAS_DNEW_HI: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        """Zero-atomic, deterministic fused backward specialized for Qwen4 HC_COUNT=4."""
        pid_b = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_G)
        mask = offs_d < G
        w0 = 1.0 + tl.load(W + 0 * G + offs_d, mask=mask, other=0.0).to(tl.float32)
        w1 = 1.0 + tl.load(W + 1 * G + offs_d, mask=mask, other=0.0).to(tl.float32)
        w2 = 1.0 + tl.load(W + 2 * G + offs_d, mask=mask, other=0.0).to(tl.float32)
        w3 = 1.0 + tl.load(W + 3 * G + offs_d, mask=mask, other=0.0).to(tl.float32)

        dw0 = tl.zeros((BLOCK_G, ), dtype=tl.float32)
        dw1 = tl.zeros((BLOCK_G, ), dtype=tl.float32)
        dw2 = tl.zeros((BLOCK_G, ), dtype=tl.float32)
        dw3 = tl.zeros((BLOCK_G, ), dtype=tl.float32)

        chunk = (N + NUM_BLOCKS - 1) // NUM_BLOCKS
        n_start = pid_b * chunk
        n_end = tl.minimum(n_start + chunk, N)
        inv_g = 1.0 / G

        for n in range(n_start, n_end):
            sb_raw = tl.load(SB + n * stride_sbn + offs_d, mask=mask, other=0.0)
            sbf = sb_raw.to(tl.float32)
            dsb_acc = tl.zeros((BLOCK_G, ), dtype=tl.float32)

            # Group 0
            nh = tl.load(NEW_HI + n * stride_nhn + 0 * stride_nhg + offs_d, mask=mask, other=0.0)
            nhf = nh.to(tl.float32)
            dyf = tl.load(DY + n * stride_dyn + 0 * stride_dyg + offs_d, mask=mask, other=0.0).to(tl.float32)
            ir = tl.load(INV_RMS + n * 4 + 0)
            iw_raw = tl.load(IW + n * stride_iwn + 0)
            iw = iw_raw.to(tl.float32)
            u = dyf * w0
            dnh = ir * (u - nhf * (ir * ir * tl.sum(u * nhf, axis=0) * inv_g))
            if HAS_DNEW_HI:
                dnh += tl.load(DNEW_HI + n * stride_dnhn + 0 * stride_dnhg + offs_d, mask=mask, other=0.0).to(
                    tl.float32)
            tl.store(DHI + n * stride_dhin + 0 * stride_dhig + offs_d, dnh.to(nh.dtype), mask=mask)
            tl.store(DIW + n * stride_diwn + 0, tl.sum(dnh * sbf, axis=0).to(iw_raw.dtype))
            dsb_acc += dnh * iw
            dw0 += dyf * (nhf * ir)

            # Group 1
            nh = tl.load(NEW_HI + n * stride_nhn + 1 * stride_nhg + offs_d, mask=mask, other=0.0)
            nhf = nh.to(tl.float32)
            dyf = tl.load(DY + n * stride_dyn + 1 * stride_dyg + offs_d, mask=mask, other=0.0).to(tl.float32)
            ir = tl.load(INV_RMS + n * 4 + 1)
            iw_raw = tl.load(IW + n * stride_iwn + 1)
            iw = iw_raw.to(tl.float32)
            u = dyf * w1
            dnh = ir * (u - nhf * (ir * ir * tl.sum(u * nhf, axis=0) * inv_g))
            if HAS_DNEW_HI:
                dnh += tl.load(DNEW_HI + n * stride_dnhn + 1 * stride_dnhg + offs_d, mask=mask, other=0.0).to(
                    tl.float32)
            tl.store(DHI + n * stride_dhin + 1 * stride_dhig + offs_d, dnh.to(nh.dtype), mask=mask)
            tl.store(DIW + n * stride_diwn + 1, tl.sum(dnh * sbf, axis=0).to(iw_raw.dtype))
            dsb_acc += dnh * iw
            dw1 += dyf * (nhf * ir)

            # Group 2
            nh = tl.load(NEW_HI + n * stride_nhn + 2 * stride_nhg + offs_d, mask=mask, other=0.0)
            nhf = nh.to(tl.float32)
            dyf = tl.load(DY + n * stride_dyn + 2 * stride_dyg + offs_d, mask=mask, other=0.0).to(tl.float32)
            ir = tl.load(INV_RMS + n * 4 + 2)
            iw_raw = tl.load(IW + n * stride_iwn + 2)
            iw = iw_raw.to(tl.float32)
            u = dyf * w2
            dnh = ir * (u - nhf * (ir * ir * tl.sum(u * nhf, axis=0) * inv_g))
            if HAS_DNEW_HI:
                dnh += tl.load(DNEW_HI + n * stride_dnhn + 2 * stride_dnhg + offs_d, mask=mask, other=0.0).to(
                    tl.float32)
            tl.store(DHI + n * stride_dhin + 2 * stride_dhig + offs_d, dnh.to(nh.dtype), mask=mask)
            tl.store(DIW + n * stride_diwn + 2, tl.sum(dnh * sbf, axis=0).to(iw_raw.dtype))
            dsb_acc += dnh * iw
            dw2 += dyf * (nhf * ir)

            # Group 3
            nh = tl.load(NEW_HI + n * stride_nhn + 3 * stride_nhg + offs_d, mask=mask, other=0.0)
            nhf = nh.to(tl.float32)
            dyf = tl.load(DY + n * stride_dyn + 3 * stride_dyg + offs_d, mask=mask, other=0.0).to(tl.float32)
            ir = tl.load(INV_RMS + n * 4 + 3)
            iw_raw = tl.load(IW + n * stride_iwn + 3)
            iw = iw_raw.to(tl.float32)
            u = dyf * w3
            dnh = ir * (u - nhf * (ir * ir * tl.sum(u * nhf, axis=0) * inv_g))
            if HAS_DNEW_HI:
                dnh += tl.load(DNEW_HI + n * stride_dnhn + 3 * stride_dnhg + offs_d, mask=mask, other=0.0).to(
                    tl.float32)
            tl.store(DHI + n * stride_dhin + 3 * stride_dhig + offs_d, dnh.to(nh.dtype), mask=mask)
            tl.store(DIW + n * stride_diwn + 3, tl.sum(dnh * sbf, axis=0).to(iw_raw.dtype))
            dsb_acc += dnh * iw
            dw3 += dyf * (nhf * ir)

            tl.store(DSB + n * stride_dsbn + offs_d, dsb_acc.to(sb_raw.dtype), mask=mask)

        base = pid_b * 4
        tl.store(PARTIAL_DW + (base + 0) * G + offs_d, dw0, mask=mask)
        tl.store(PARTIAL_DW + (base + 1) * G + offs_d, dw1, mask=mask)
        tl.store(PARTIAL_DW + (base + 2) * G + offs_d, dw2, mask=mask)
        tl.store(PARTIAL_DW + (base + 3) * G + offs_d, dw3, mask=mask)

    @triton.jit(do_not_specialize=['N'])
    def _inject_grouped_rmsnorm_bwd_generic_kernel(
        NEW_HI,
        SB,
        IW,
        W,
        DY,
        DNEW_HI,
        INV_RMS,
        DHI,
        DSB_FP32,
        DIW,
        PARTIAL_DW,
        stride_nhn,
        stride_nhg,
        stride_sbn,
        stride_iwn,
        stride_dyn,
        stride_dyg,
        stride_dnhn,
        stride_dnhg,
        stride_dhin,
        stride_dhig,
        stride_diwn,
        N,
        HC_COUNT,
        G,
        NUM_BLOCKS,
        HAS_DNEW_HI: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_G)
        mask = offs_d < G
        one_plus_w = 1.0 + tl.load(W + g * G + offs_d, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_G, ), dtype=tl.float32)

        chunk = (N + NUM_BLOCKS - 1) // NUM_BLOCKS
        n_start = pid_b * chunk
        n_end = tl.minimum(n_start + chunk, N)
        inv_g = 1.0 / G

        for n in range(n_start, n_end):
            nh = tl.load(NEW_HI + n * stride_nhn + g * stride_nhg + offs_d, mask=mask, other=0.0)
            nhf = nh.to(tl.float32)
            sb_raw = tl.load(SB + n * stride_sbn + offs_d, mask=mask, other=0.0)
            sbf = sb_raw.to(tl.float32)
            dyf = tl.load(DY + n * stride_dyn + g * stride_dyg + offs_d, mask=mask, other=0.0).to(tl.float32)
            ir = tl.load(INV_RMS + n * HC_COUNT + g)
            iw_raw = tl.load(IW + n * stride_iwn + g)
            iw = iw_raw.to(tl.float32)
            u = dyf * one_plus_w
            dnh = ir * (u - nhf * (ir * ir * tl.sum(u * nhf, axis=0) * inv_g))
            if HAS_DNEW_HI:
                dnh += tl.load(DNEW_HI + n * stride_dnhn + g * stride_dnhg + offs_d, mask=mask, other=0.0).to(
                    tl.float32)
            tl.store(DHI + n * stride_dhin + g * stride_dhig + offs_d, dnh.to(nh.dtype), mask=mask)
            tl.store(DIW + n * stride_diwn + g, tl.sum(dnh * sbf, axis=0).to(iw_raw.dtype))
            tl.atomic_add(DSB_FP32 + n * G + offs_d, dnh * iw, mask=mask)
            dw_acc += dyf * (nhf * ir)

        tl.store(PARTIAL_DW + (pid_b * HC_COUNT + g) * G + offs_d, dw_acc, mask=mask)

    @triton.jit(do_not_specialize=['N'])
    def _residual_inject_fwd_kernel(
        HI,
        SB,
        IW,
        OUT,
        stride_hin,
        stride_hig,
        stride_sbn,
        stride_iwn,
        stride_on,
        stride_og,
        N,
        G,
        HC_COUNT: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        if n >= N:
            return
        offs_d = tl.arange(0, BLOCK_G)
        mask = offs_d < G
        sbf = tl.load(SB + n * stride_sbn + offs_d, mask=mask, other=0.0).to(tl.float32)
        for g in tl.static_range(HC_COUNT):
            hi_val = tl.load(HI + n * stride_hin + g * stride_hig + offs_d, mask=mask, other=0.0)
            iw_val = tl.load(IW + n * stride_iwn + g).to(tl.float32)
            inj = (sbf * iw_val).to(hi_val.dtype)
            out = (hi_val.to(tl.float32) + inj.to(tl.float32)).to(hi_val.dtype)
            tl.store(OUT + n * stride_on + g * stride_og + offs_d, out, mask=mask)

    @triton.jit(do_not_specialize=['N'])
    def _residual_inject_bwd_kernel(
        DOUT,
        SB,
        IW,
        DSB,
        DIW,
        stride_don,
        stride_dog,
        stride_sbn,
        stride_iwn,
        stride_dsbn,
        stride_diwn,
        N,
        G,
        HC_COUNT: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        if n >= N:
            return
        offs_d = tl.arange(0, BLOCK_G)
        mask = offs_d < G
        sb_raw = tl.load(SB + n * stride_sbn + offs_d, mask=mask, other=0.0)
        sbf = sb_raw.to(tl.float32)
        dsb_acc = tl.zeros((BLOCK_G, ), dtype=tl.float32)
        for g in tl.static_range(HC_COUNT):
            dof = tl.load(DOUT + n * stride_don + g * stride_dog + offs_d, mask=mask, other=0.0).to(tl.float32)
            iw_raw = tl.load(IW + n * stride_iwn + g)
            iw_val = iw_raw.to(tl.float32)
            dsb_acc += dof * iw_val
            tl.store(DIW + n * stride_diwn + g, tl.sum(dof * sbf, axis=0).to(iw_raw.dtype))
        tl.store(DSB + n * stride_dsbn + offs_d, dsb_acc.to(sb_raw.dtype), mask=mask)

    @triton.jit(do_not_specialize=['N'])
    def _hc_scaled_silu_fwd_kernel(X, OUT, N, inv_hc, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
        z = x * inv_hc
        y = z * tl.sigmoid(z)
        tl.store(OUT + offs, y.to(OUT.dtype.element_ty), mask=m)

    @triton.jit(do_not_specialize=['N'])
    def _hc_scaled_silu_bwd_kernel(X, DOUT, DX, N, inv_hc, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(DOUT + offs, mask=m, other=0.0).to(tl.float32)
        z = x * inv_hc
        s = tl.sigmoid(z)
        dx = dy * inv_hc * s * (1.0 + z * (1.0 - s))
        tl.store(DX + offs, dx.to(DX.dtype.element_ty), mask=m)

    @triton.jit(do_not_specialize=['N'])
    def _hc_scaled_sigmoid2_fwd_kernel(X, OUT, N, inv_hc, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
        y = 2.0 * tl.sigmoid(x * inv_hc)
        tl.store(OUT + offs, y.to(OUT.dtype.element_ty), mask=m)

    @triton.jit(do_not_specialize=['N'])
    def _hc_scaled_sigmoid2_bwd_kernel(Y, DOUT, DX, N, inv_hc, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        y = tl.load(Y + offs, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(DOUT + offs, mask=m, other=0.0).to(tl.float32)
        s = 0.5 * y
        dx = dy * (2.0 * inv_hc) * s * (1.0 - s)
        tl.store(DX + offs, dx.to(DX.dtype.element_ty), mask=m)

    @triton.jit(do_not_specialize=['N'])
    def _hc_sigmoid_mix_mean_fwd_kernel(
        UP,
        HN,
        OUT,
        stride_upn,
        stride_upg,
        stride_hnn,
        stride_hng,
        stride_on,
        N,
        G,
        inv_hc,
        HC_COUNT: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        if n >= N:
            return
        offs = tl.arange(0, BLOCK_G)
        mask = offs < G
        acc = tl.zeros((BLOCK_G, ), dtype=tl.float32)
        for g in tl.static_range(HC_COUNT):
            u = tl.load(UP + n * stride_upn + g * stride_upg + offs, mask=mask, other=0.0).to(tl.float32)
            h = tl.load(HN + n * stride_hnn + g * stride_hng + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.sigmoid(u).to(OUT.dtype.element_ty).to(tl.float32)
            acc += (w * h).to(OUT.dtype.element_ty).to(tl.float32)
        tl.store(OUT + n * stride_on + offs, (acc * inv_hc).to(OUT.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=['N'])
    def _hc_sigmoid_mix_mean_bwd_kernel(
        UP,
        HN,
        DOUT,
        DUP,
        DHN,
        stride_upn,
        stride_upg,
        stride_hnn,
        stride_hng,
        stride_don,
        stride_dupn,
        stride_dupg,
        stride_dhnn,
        stride_dhng,
        N,
        G,
        inv_hc,
        HC_COUNT: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        if n >= N:
            return
        offs = tl.arange(0, BLOCK_G)
        mask = offs < G
        dy = tl.load(DOUT + n * stride_don + offs, mask=mask, other=0.0).to(tl.float32) * inv_hc
        for g in tl.static_range(HC_COUNT):
            u = tl.load(UP + n * stride_upn + g * stride_upg + offs, mask=mask, other=0.0).to(tl.float32)
            h = tl.load(HN + n * stride_hnn + g * stride_hng + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.sigmoid(u)
            dh = (dy * w).to(DHN.dtype.element_ty)
            du = (dy * h * w * (1.0 - w)).to(DUP.dtype.element_ty)
            tl.store(DHN + n * stride_dhnn + g * stride_dhng + offs, dh, mask=mask)
            tl.store(DUP + n * stride_dupn + g * stride_dupg + offs, du, mask=mask)


class _FusedGroupedRMSNormFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, group_size: int):
        orig_shape = x.shape
        dim = orig_shape[-1]
        hc_count = dim // group_size
        N = x.numel() // dim
        x_3d = x.contiguous().view(N, hc_count, group_size)
        w_c = weight.contiguous()
        y_3d = torch.empty_like(x_3d)
        inv_rms = torch.empty((N, hc_count), device=x.device, dtype=torch.float32)
        if N > 0:
            block_g = triton.next_power_of_2(group_size)
            num_warps = 8 if block_g >= 2048 else 4
            _grouped_rmsnorm_fwd_kernel[(N, hc_count)](
                x_3d,
                w_c,
                y_3d,
                inv_rms,
                x_3d.stride(0),
                x_3d.stride(1),
                y_3d.stride(0),
                y_3d.stride(1),
                N,
                group_size,
                eps,
                BLOCK_G=block_g,
                num_warps=num_warps,
            )
        ctx.save_for_backward(x_3d, w_c, inv_rms)
        ctx.group_size = group_size
        ctx.hc_count = hc_count
        ctx.orig_shape = orig_shape
        return y_3d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_3d, w_c, inv_rms = ctx.saved_tensors
        N, hc_count, group_size = x_3d.shape
        dy_3d = grad_y.contiguous().view(N, hc_count, group_size)
        dx_3d = torch.empty_like(x_3d)
        if N == 0:
            dw = torch.zeros_like(w_c) if ctx.needs_input_grad[1] else None
            return dx_3d.view(ctx.orig_shape), dw, None, None
        num_blocks = min(256, N)
        partial_dw = torch.empty((num_blocks, hc_count, group_size), device=x_3d.device, dtype=torch.float32)
        block_g = triton.next_power_of_2(group_size)
        num_warps = 8 if block_g >= 2048 else 4
        _grouped_rmsnorm_bwd_kernel[(num_blocks, hc_count)](
            x_3d,
            w_c,
            dy_3d,
            inv_rms,
            dx_3d,
            partial_dw,
            x_3d.stride(0),
            x_3d.stride(1),
            dy_3d.stride(0),
            dy_3d.stride(1),
            dx_3d.stride(0),
            dx_3d.stride(1),
            N,
            hc_count,
            group_size,
            num_blocks,
            BLOCK_G=block_g,
            num_warps=num_warps,
        )
        dw = partial_dw.sum(dim=0).reshape(-1).to(w_c.dtype) if ctx.needs_input_grad[1] else None
        return dx_3d.view(ctx.orig_shape), dw, None, None


class _FusedInjectGroupedRMSNormFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, hyper_input: torch.Tensor, subblock_out: torch.Tensor, inj_weights: torch.Tensor,
                weight: torch.Tensor, eps: float, hc_count: int, group_size: int):
        orig_hi_shape = hyper_input.shape
        orig_sb_shape = subblock_out.shape
        orig_iw_shape = inj_weights.shape
        dim = hc_count * group_size
        N = hyper_input.numel() // dim
        hi_3d = hyper_input.contiguous().view(N, hc_count, group_size)
        sb_2d = subblock_out.contiguous().view(N, group_size)
        iw_2d = inj_weights.contiguous().view(N, hc_count)
        w_c = weight.contiguous()
        new_hi_3d = torch.empty_like(hi_3d)
        y_3d = torch.empty_like(hi_3d)
        inv_rms = torch.empty((N, hc_count), device=hyper_input.device, dtype=torch.float32)
        if N > 0:
            block_g = triton.next_power_of_2(group_size)
            num_warps = 8 if block_g >= 2048 else 4
            _inject_grouped_rmsnorm_fwd_kernel[(N, hc_count)](
                hi_3d,
                sb_2d,
                iw_2d,
                w_c,
                new_hi_3d,
                y_3d,
                inv_rms,
                hi_3d.stride(0),
                hi_3d.stride(1),
                sb_2d.stride(0),
                iw_2d.stride(0),
                new_hi_3d.stride(0),
                new_hi_3d.stride(1),
                y_3d.stride(0),
                y_3d.stride(1),
                N,
                hc_count,
                group_size,
                eps,
                BLOCK_G=block_g,
                num_warps=num_warps,
            )
        ctx.save_for_backward(new_hi_3d, sb_2d, iw_2d, w_c, inv_rms)
        ctx.orig_hi_shape = orig_hi_shape
        ctx.orig_sb_shape = orig_sb_shape
        ctx.orig_iw_shape = orig_iw_shape
        return new_hi_3d.view(orig_hi_shape), y_3d.view(orig_hi_shape)

    @staticmethod
    def backward(ctx, grad_new_hi: torch.Tensor, grad_y: torch.Tensor):
        new_hi_3d, sb_2d, iw_2d, w_c, inv_rms = ctx.saved_tensors
        N, hc_count, group_size = new_hi_3d.shape
        dhi_3d = torch.empty_like(new_hi_3d)
        dsb_2d = torch.empty_like(sb_2d)
        diw_2d = torch.empty_like(iw_2d)
        if N == 0:
            dw = torch.zeros_like(w_c) if ctx.needs_input_grad[3] else None
            return dhi_3d.view(ctx.orig_hi_shape), dsb_2d.view(ctx.orig_sb_shape), diw_2d.view(
                ctx.orig_iw_shape), dw, None, None, None

        dy_3d = (grad_y if grad_y is not None else torch.zeros_like(new_hi_3d)).contiguous().view(
            N, hc_count, group_size)
        has_dnew_hi = grad_new_hi is not None
        dnew_hi_3d = grad_new_hi.contiguous().view(N, hc_count, group_size) if has_dnew_hi else dy_3d
        num_blocks = min(256, N)
        partial_dw = torch.empty((num_blocks, hc_count, group_size), device=new_hi_3d.device, dtype=torch.float32)
        block_g = triton.next_power_of_2(group_size)
        num_warps = 8 if block_g >= 2048 else 4

        if hc_count == 4:
            _inject_grouped_rmsnorm_bwd_hc4_kernel[(num_blocks, )](
                new_hi_3d,
                sb_2d,
                iw_2d,
                w_c,
                dy_3d,
                dnew_hi_3d,
                inv_rms,
                dhi_3d,
                dsb_2d,
                diw_2d,
                partial_dw,
                new_hi_3d.stride(0),
                new_hi_3d.stride(1),
                sb_2d.stride(0),
                iw_2d.stride(0),
                dy_3d.stride(0),
                dy_3d.stride(1),
                dnew_hi_3d.stride(0),
                dnew_hi_3d.stride(1),
                dhi_3d.stride(0),
                dhi_3d.stride(1),
                dsb_2d.stride(0),
                diw_2d.stride(0),
                N,
                group_size,
                num_blocks,
                HAS_DNEW_HI=has_dnew_hi,
                BLOCK_G=block_g,
                num_warps=num_warps,
            )
        else:
            dsb_fp32 = torch.zeros((N, group_size), device=sb_2d.device, dtype=torch.float32)
            _inject_grouped_rmsnorm_bwd_generic_kernel[(num_blocks, hc_count)](
                new_hi_3d,
                sb_2d,
                iw_2d,
                w_c,
                dy_3d,
                dnew_hi_3d,
                inv_rms,
                dhi_3d,
                dsb_fp32,
                diw_2d,
                partial_dw,
                new_hi_3d.stride(0),
                new_hi_3d.stride(1),
                sb_2d.stride(0),
                iw_2d.stride(0),
                dy_3d.stride(0),
                dy_3d.stride(1),
                dnew_hi_3d.stride(0),
                dnew_hi_3d.stride(1),
                dhi_3d.stride(0),
                dhi_3d.stride(1),
                diw_2d.stride(0),
                N,
                hc_count,
                group_size,
                num_blocks,
                HAS_DNEW_HI=has_dnew_hi,
                BLOCK_G=block_g,
                num_warps=num_warps,
            )
            dsb_2d = dsb_fp32.to(sb_2d.dtype)

        dw = partial_dw.sum(dim=0).reshape(-1).to(w_c.dtype) if ctx.needs_input_grad[3] else None
        return (
            dhi_3d.view(ctx.orig_hi_shape),
            dsb_2d.view(ctx.orig_sb_shape),
            diw_2d.view(ctx.orig_iw_shape),
            dw,
            None,
            None,
            None,
        )


class _FusedResidualInjectFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, hyper_input: torch.Tensor, subblock_out: torch.Tensor, inj_weights: torch.Tensor):
        orig_hi_shape = hyper_input.shape
        orig_sb_shape = subblock_out.shape
        orig_iw_shape = inj_weights.shape
        hc_count = inj_weights.shape[-1]
        group_size = subblock_out.shape[-1]
        N = subblock_out.numel() // group_size
        hi_3d = hyper_input.contiguous().view(N, hc_count, group_size)
        sb_2d = subblock_out.contiguous().view(N, group_size)
        iw_2d = inj_weights.contiguous().view(N, hc_count)
        out_3d = torch.empty_like(hi_3d)
        if N > 0:
            block_g = triton.next_power_of_2(group_size)
            num_warps = 8 if block_g >= 2048 else 4
            _residual_inject_fwd_kernel[(N, )](
                hi_3d,
                sb_2d,
                iw_2d,
                out_3d,
                hi_3d.stride(0),
                hi_3d.stride(1),
                sb_2d.stride(0),
                iw_2d.stride(0),
                out_3d.stride(0),
                out_3d.stride(1),
                N,
                group_size,
                HC_COUNT=hc_count,
                BLOCK_G=block_g,
                num_warps=num_warps,
            )
        ctx.save_for_backward(sb_2d, iw_2d)
        ctx.orig_hi_shape = orig_hi_shape
        ctx.orig_sb_shape = orig_sb_shape
        ctx.orig_iw_shape = orig_iw_shape
        ctx.hc_count = hc_count
        return out_3d.view(orig_hi_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        sb_2d, iw_2d = ctx.saved_tensors
        hc_count = ctx.hc_count
        N, group_size = sb_2d.shape
        dsb_2d = torch.empty_like(sb_2d)
        diw_2d = torch.empty_like(iw_2d)
        if N > 0:
            dout_3d = grad_out.contiguous().view(N, hc_count, group_size)
            block_g = triton.next_power_of_2(group_size)
            num_warps = 8 if block_g >= 2048 else 4
            _residual_inject_bwd_kernel[(N, )](
                dout_3d,
                sb_2d,
                iw_2d,
                dsb_2d,
                diw_2d,
                dout_3d.stride(0),
                dout_3d.stride(1),
                sb_2d.stride(0),
                iw_2d.stride(0),
                dsb_2d.stride(0),
                diw_2d.stride(0),
                N,
                group_size,
                HC_COUNT=hc_count,
                BLOCK_G=block_g,
                num_warps=num_warps,
            )
        # dL/d(hyper_input) == grad_out identically (zero extra HBM copy!)
        return grad_out, dsb_2d.view(ctx.orig_sb_shape), diw_2d.view(ctx.orig_iw_shape)


def _fused_grouped_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, group_size: int):
    if not _use_hc_fused_kernel() or not (x.is_cuda and weight.is_cuda):
        return None
    if group_size > 8192 or x.shape[-1] % group_size != 0:
        return None
    return _FusedGroupedRMSNormFn.apply(x, weight, eps, group_size)


def _fused_inject_grouped_rmsnorm(hyper_input: torch.Tensor, subblock_out: torch.Tensor, inj_weights: torch.Tensor,
                                  weight: torch.Tensor, eps: float, hc_count: int, group_size: int):
    if not _use_hc_fused_kernel() or not (hyper_input.is_cuda and subblock_out.is_cuda and inj_weights.is_cuda
                                          and weight.is_cuda):
        return None
    if group_size > 8192 or hyper_input.shape[-1] != hc_count * group_size:
        return None
    return _FusedInjectGroupedRMSNormFn.apply(hyper_input, subblock_out, inj_weights, weight, eps, hc_count, group_size)


def fused_residual_inject(hyper_input: torch.Tensor, subblock_out: torch.Tensor,
                          inj_weights: torch.Tensor) -> torch.Tensor:
    """Fused ``hyper_input + (subblock_out.unsqueeze(-2) * inj_weights.unsqueeze(-1)).flatten(-2)``."""
    hc_count = inj_weights.shape[-1]
    group_size = subblock_out.shape[-1]
    if (_use_hc_fused_kernel() and hyper_input.is_cuda and subblock_out.is_cuda and inj_weights.is_cuda
            and group_size <= 8192 and hyper_input.shape[-1] == hc_count * group_size):
        return _FusedResidualInjectFn.apply(hyper_input, subblock_out, inj_weights)
    injection = subblock_out.unsqueeze(-2) * inj_weights.unsqueeze(-1)
    return hyper_input + injection.flatten(-2)


def _duplicated_linear(config, input_size: int, output_size: int) -> TELinear:
    """Replicated projection: TELinear so LoRA can wrap it.

    ``dispatch_megatron`` only wraps TE classes into ``LoraParallelLinear``, which the
    bridge's PEFT export keys off. ``parallel_mode='duplicated'`` because
    ``block_inject_weight``'s output is hc_count (4) and cannot be split across TP=8.
    """
    return TELinear(
        input_size=input_size,
        output_size=output_size,
        parallel_mode='duplicated',
        config=config,
        init_method=config.init_method,
        bias=False,
        skip_bias_add=True,
        skip_weight_param_allocation=False,
    )


class Qwen4ExpTextGroupedRMSNorm(nn.Module):

    def __init__(self, dim: int, group_size: int, eps: float = 1e-6, dtype=None, sequence_parallel: bool = False):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype))
        self.group_size = group_size
        if dim % group_size != 0:
            raise ValueError(f'hidden_size ({dim}) must be divisible by group_size ({group_size}).')
        self.weight.sequence_parallel = sequence_parallel

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(*x.shape[:-1], -1, self.group_size)
        out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.flatten(-2)

    def forward(self, x):
        fast_fn = globals().get('_fused_grouped_rmsnorm')
        if fast_fn is not None and x.is_cuda and self.weight.is_cuda:
            out = fast_fn(x, self.weight, self.eps, self.group_size)
            if out is not None:
                return out
        output = self._norm(x.float())
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

    def extra_repr(self):
        return f'{tuple(self.weight.shape)}, eps={self.eps}'


class _HCScaledSiLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, hc_count: int):
        x_c = x.contiguous()
        out = torch.empty_like(x_c)
        n = x_c.numel()
        inv_hc = 1.0 / float(hc_count)
        if n > 0:
            BLOCK = 1024
            _hc_scaled_silu_fwd_kernel[(triton.cdiv(n, BLOCK), )](x_c, out, n, inv_hc, BLOCK=BLOCK, num_warps=4)
        ctx.save_for_backward(x_c)
        ctx.inv_hc = inv_hc
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x_c,) = ctx.saved_tensors
        dy = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        n = x_c.numel()
        if n > 0:
            BLOCK = 1024
            _hc_scaled_silu_bwd_kernel[(triton.cdiv(n, BLOCK), )](x_c, dy, dx, n, ctx.inv_hc, BLOCK=BLOCK, num_warps=4)
        return dx, None


class _HCScaledSigmoid2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, hc_count: int):
        x_c = x.contiguous()
        out = torch.empty_like(x_c)
        n = x_c.numel()
        inv_hc = 1.0 / float(hc_count)
        if n > 0:
            BLOCK = 1024
            _hc_scaled_sigmoid2_fwd_kernel[(triton.cdiv(n, BLOCK), )](x_c, out, n, inv_hc, BLOCK=BLOCK, num_warps=4)
        ctx.save_for_backward(out)
        ctx.inv_hc = inv_hc
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (y_c,) = ctx.saved_tensors
        dy = grad_out.contiguous()
        dx = torch.empty_like(y_c)
        n = y_c.numel()
        if n > 0:
            BLOCK = 1024
            _hc_scaled_sigmoid2_bwd_kernel[(triton.cdiv(n, BLOCK), )](
                y_c, dy, dx, n, ctx.inv_hc, BLOCK=BLOCK, num_warps=4
            )
        return dx, None


class _HCSigmoidMixMeanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, up_out: torch.Tensor, hi_normed: torch.Tensor, hc_count: int, hidden_size: int):
        orig_shape = up_out.shape
        out_shape = (*orig_shape[:-1], hidden_size)
        N = up_out.numel() // (hc_count * hidden_size)
        up_3d = up_out.contiguous().view(N, hc_count, hidden_size)
        hn_3d = hi_normed.contiguous().view(N, hc_count, hidden_size)
        out_2d = torch.empty((N, hidden_size), device=up_out.device, dtype=up_out.dtype)
        inv_hc = 1.0 / float(hc_count)
        if N > 0:
            block_g = triton.next_power_of_2(hidden_size)
            num_warps = 8 if block_g >= 2048 else 4
            _hc_sigmoid_mix_mean_fwd_kernel[(N, )](
                up_3d,
                hn_3d,
                out_2d,
                up_3d.stride(0),
                up_3d.stride(1),
                hn_3d.stride(0),
                hn_3d.stride(1),
                out_2d.stride(0),
                N,
                hidden_size,
                inv_hc,
                HC_COUNT=hc_count,
                BLOCK_G=block_g,
                num_warps=num_warps,
            )
        ctx.save_for_backward(up_3d, hn_3d)
        ctx.meta = (orig_shape, hc_count, hidden_size, inv_hc)
        return out_2d.view(out_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        up_3d, hn_3d = ctx.saved_tensors
        orig_shape, hc_count, hidden_size, inv_hc = ctx.meta
        N = up_3d.shape[0]
        dy_2d = grad_out.contiguous().view(N, hidden_size)
        dup_3d = torch.empty_like(up_3d)
        dhn_3d = torch.empty_like(hn_3d)
        if N > 0:
            block_g = triton.next_power_of_2(hidden_size)
            num_warps = 8 if block_g >= 2048 else 4
            _hc_sigmoid_mix_mean_bwd_kernel[(N, )](
                up_3d,
                hn_3d,
                dy_2d,
                dup_3d,
                dhn_3d,
                up_3d.stride(0),
                up_3d.stride(1),
                hn_3d.stride(0),
                hn_3d.stride(1),
                dy_2d.stride(0),
                dup_3d.stride(0),
                dup_3d.stride(1),
                dhn_3d.stride(0),
                dhn_3d.stride(1),
                N,
                hidden_size,
                inv_hc,
                HC_COUNT=hc_count,
                BLOCK_G=block_g,
                num_warps=num_warps,
            )
        return dup_3d.view(orig_shape), dhn_3d.view(orig_shape), None, None


@torch.compile
def _mix_elementwise_compiled(down_out: torch.Tensor, hc_count: int) -> torch.Tensor:
    return F.silu(down_out / hc_count)


@torch.compile
def _mix_and_reduce_compiled(up_out: torch.Tensor, hyper_input_normed: torch.Tensor, hc_count: int,
                             hidden_size: int) -> torch.Tensor:
    w = torch.sigmoid(up_out).unflatten(-1, (hc_count, hidden_size))
    return (w * hyper_input_normed.unflatten(-1, (hc_count, hidden_size))).mean(dim=-2)


def _mix_elementwise(down_out: torch.Tensor, hc_count: int) -> torch.Tensor:
    """silu(down/hc) -- the pre-up-projection half of the gate chain."""
    if _use_hc_v2_kernel() and down_out.is_cuda:
        return _HCScaledSiLUFn.apply(down_out, hc_count)
    return _mix_elementwise_compiled(down_out, hc_count)


def _mix_and_reduce(up_out: torch.Tensor, hyper_input_normed: torch.Tensor, hc_count: int,
                    hidden_size: int) -> torch.Tensor:
    """sigmoid -> unflatten -> multiply -> mean, the post-up-projection half."""
    if _use_hc_v2_kernel() and up_out.is_cuda and hyper_input_normed.is_cuda and hidden_size <= 8192:
        return _HCSigmoidMixMeanFn.apply(up_out, hyper_input_normed, hc_count, hidden_size)
    return _mix_and_reduce_compiled(up_out, hyper_input_normed, hc_count, hidden_size)


def _block_inject_act(logits: torch.Tensor, hc_count: int) -> torch.Tensor:
    if _use_hc_v2_kernel() and logits.is_cuda:
        return _HCScaledSigmoid2Fn.apply(logits, hc_count)
    return 2 * torch.sigmoid(logits / hc_count)


class Qwen4ExpTextGatedResidual(nn.Module):

    def __init__(self, config, use_combine: bool = True):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        hc_hidden_size = self.hc_count * self.hidden_size
        # (transformers: Qwen4ExpTextRMSNorm(hc_hidden_size, group_size=self.hidden_size,
        #  eps=config.rms_norm_eps); layernorm_epsilon is mcore's rms_norm_eps.)
        self.hc_norm = Qwen4ExpTextGroupedRMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.layernorm_epsilon, dtype=config.params_dtype)
        self.input_mix_weight_down = _duplicated_linear(config, hc_hidden_size, config.hc_lowrank)
        self.input_mix_weight_up = _duplicated_linear(config, config.hc_lowrank, hc_hidden_size)
        self.block_inject_weight = _duplicated_linear(config, hc_hidden_size, self.hc_count) if use_combine else None
        # mcore-specific: SP grad flag on the replicated weights.
        for param in self.parameters():
            param.sequence_parallel = config.sequence_parallel

    def forward(self, hyper_input: torch.Tensor, residual_inject=None) -> Tuple[torch.Tensor, ...]:
        # Mirrors transformers `Qwen4ExpTextGatedResidual.forward` line by line.
        if hyper_input.shape[-1] != self.hc_count * self.hidden_size:
            raise ValueError(f'Expected {self.hc_count * self.hidden_size} hyper-connection features, '
                             f'got {hyper_input.shape[-1]}.')
        if residual_inject is not None:
            subblock_out, prev_inj_weights = residual_inject
            fused_fn = globals().get('_fused_inject_grouped_rmsnorm')
            fused_out = None
            if fused_fn is not None and hyper_input.is_cuda and hasattr(self.hc_norm, 'weight'):
                fused_out = fused_fn(hyper_input, subblock_out, prev_inj_weights, self.hc_norm.weight,
                                     self.hc_norm.eps, self.hc_count, self.hidden_size)
            if fused_out is not None:
                hyper_input, hyper_input_normed = fused_out
            else:
                injection = subblock_out.unsqueeze(-2) * prev_inj_weights.unsqueeze(-1)
                hyper_input = hyper_input + injection.flatten(-2)
                hyper_input_normed = self.hc_norm(hyper_input)
        else:
            hyper_input_normed = self.hc_norm(hyper_input)
        # TELinear returns (output, bias); keep the linears outside the compiled region so TE's
        # own fused kernels and FP8 bookkeeping stay untouched.
        input_mix_weight = _mix_elementwise(self.input_mix_weight_down(hyper_input_normed)[0], self.hc_count)
        input_mix_weight = self.input_mix_weight_up(input_mix_weight)[0]
        mixed_input = _mix_and_reduce(input_mix_weight, hyper_input_normed, self.hc_count, self.hidden_size)
        if self.block_inject_weight is None:
            return mixed_input
        injection_weights = _block_inject_act(self.block_inject_weight(hyper_input_normed)[0], self.hc_count)
        return mixed_input, hyper_input, injection_weights
