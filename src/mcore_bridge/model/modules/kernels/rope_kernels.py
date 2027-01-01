# Copyright (c) ModelScope Contributors. All rights reserved.
"""Zero-recompile dynamic-S Fused Triton Partial mRoPE kernel (forward + backward).

Replaces the 7-kernel unfused path in ``TransformerLayer._patch_apply_rotary_pos_emb``:
    t, t_pass = t[..., :rot_dim], t[..., rot_dim:]
    cos_ = (torch.cos(freqs) * mscale).to(t.dtype)
    sin_ = (torch.sin(freqs) * mscale).to(t.dtype)
    t = (t * cos_) + (_rotate_half(t, rotary_interleaved) * sin_)
    return torch.cat((t, t_pass), dim=-1)

Key properties:
- Single pass over HBM for both rotated (0..rot_dim) and pass-through (rot_dim..D) channels;
  eliminates cos/sin allocations, slice copies, and torch.cat round-trips.
- Reads strided ``t`` views directly (no upfront ``.contiguous()`` copy).
- Saves only ``freqs`` for backward (zero cos/sin activation memory).
- Uses ``do_not_specialize`` on dynamic sequence length ``S`` and strides -> zero recompiles
  under ``padding_free`` variable-length training.
"""
from __future__ import annotations

import os
import torch

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAVE_TRITON = False

FUSED_PARTIAL_ROPE_ENV = 'MCORE_BRIDGE_FUSED_PARTIAL_ROPE'


def use_fused_partial_rope() -> bool:
    return _HAVE_TRITON and os.environ.get(FUSED_PARTIAL_ROPE_ENV, '1').strip().lower() not in (
        '0', 'false', 'no', 'off'
    )


if _HAVE_TRITON:

    @triton.jit(
        do_not_specialize=[
            'S', 'B', 'H', 'D', 'ROT_DIM',
            'stride_ts', 'stride_tb', 'stride_th', 'stride_td',
            'stride_fs', 'stride_fb', 'stride_fh', 'stride_fd',
            'stride_os', 'stride_ob', 'stride_oh', 'stride_od',
        ]
    )
    def _partial_rope_half_kernel(
        T_PTR,
        F_PTR,
        O_PTR,
        S,
        B,
        H,
        D,
        ROT_DIM,
        stride_ts,
        stride_tb,
        stride_th,
        stride_td,
        stride_fs,
        stride_fb,
        stride_fh,
        stride_fd,
        stride_os,
        stride_ob,
        stride_oh,
        stride_od,
        mscale,
        sin_sign,
        IS_BWD: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_PASS: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh - b * H

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        s_mask = s_offs < S
        half = ROT_DIM // 2

        t_base = s_offs * stride_ts + b * stride_tb + h * stride_th
        f_base = s_offs * stride_fs + b * stride_fb + h * stride_fh
        o_base = s_offs * stride_os + b * stride_ob + h * stride_oh

        offs_h = tl.arange(0, BLOCK_HALF)
        m_h = s_mask[:, None] & (offs_h[None, :] < half)
        offs_h2 = offs_h + half

        x1 = tl.load(T_PTR + t_base[:, None] + offs_h[None, :] * stride_td, mask=m_h, other=0.0)
        x2 = tl.load(T_PTR + t_base[:, None] + offs_h2[None, :] * stride_td, mask=m_h, other=0.0)
        f1 = tl.load(F_PTR + f_base[:, None] + offs_h[None, :] * stride_fd, mask=m_h, other=0.0).to(tl.float32)
        f2 = tl.load(F_PTR + f_base[:, None] + offs_h2[None, :] * stride_fd, mask=m_h, other=0.0).to(tl.float32)

        t_dtype = O_PTR.dtype.element_ty
        c1 = (tl.cos(f1) * mscale).to(t_dtype).to(tl.float32)
        s1 = (tl.sin(f1) * mscale * sin_sign).to(t_dtype).to(tl.float32)
        c2 = (tl.cos(f2) * mscale).to(t_dtype).to(tl.float32)
        s2 = (tl.sin(f2) * mscale * sin_sign).to(t_dtype).to(tl.float32)

        x1f = x1.to(tl.float32)
        x2f = x2.to(tl.float32)
        if IS_BWD:
            # Exact adjoint of y1 = x1*c1 - x2*s1, y2 = x2*c2 + x1*s2
            y1 = (x1f * c1 + x2f * s2).to(t_dtype)
            y2 = (x2f * c2 - x1f * s1).to(t_dtype)
        else:
            y1 = (x1f * c1 - x2f * s1).to(t_dtype)
            y2 = (x2f * c2 + x1f * s2).to(t_dtype)

        tl.store(O_PTR + o_base[:, None] + offs_h[None, :] * stride_od, y1, mask=m_h)
        tl.store(O_PTR + o_base[:, None] + offs_h2[None, :] * stride_od, y2, mask=m_h)

        # Copy unrotated pass-through channels [ROT_DIM .. D) in the same kernel pass
        pass_dim = D - ROT_DIM
        if pass_dim > 0:
            for p0 in range(0, pass_dim, BLOCK_PASS):
                offs_p = ROT_DIM + p0 + tl.arange(0, BLOCK_PASS)
                m_p = s_mask[:, None] & (offs_p[None, :] < D)
                vp = tl.load(T_PTR + t_base[:, None] + offs_p[None, :] * stride_td, mask=m_p, other=0.0)
                tl.store(O_PTR + o_base[:, None] + offs_p[None, :] * stride_od, vp, mask=m_p)

    @triton.jit(
        do_not_specialize=[
            'S', 'B', 'H', 'D', 'ROT_DIM',
            'stride_ts', 'stride_tb', 'stride_th', 'stride_td',
            'stride_fs', 'stride_fb', 'stride_fh', 'stride_fd',
            'stride_os', 'stride_ob', 'stride_oh', 'stride_od',
        ]
    )
    def _partial_rope_interleaved_kernel(
        T_PTR,
        F_PTR,
        O_PTR,
        S,
        B,
        H,
        D,
        ROT_DIM,
        stride_ts,
        stride_tb,
        stride_th,
        stride_td,
        stride_fs,
        stride_fb,
        stride_fh,
        stride_fd,
        stride_os,
        stride_ob,
        stride_oh,
        stride_od,
        mscale,
        sin_sign,
        IS_BWD: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_PASS: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh - b * H

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        s_mask = s_offs < S
        half = ROT_DIM // 2

        t_base = s_offs * stride_ts + b * stride_tb + h * stride_th
        f_base = s_offs * stride_fs + b * stride_fb + h * stride_fh
        o_base = s_offs * stride_os + b * stride_ob + h * stride_oh

        offs_p2 = tl.arange(0, BLOCK_HALF)
        m_h = s_mask[:, None] & (offs_p2[None, :] < half)
        idx_e = offs_p2 * 2
        idx_o = idx_e + 1

        xe = tl.load(T_PTR + t_base[:, None] + idx_e[None, :] * stride_td, mask=m_h, other=0.0)
        xo = tl.load(T_PTR + t_base[:, None] + idx_o[None, :] * stride_td, mask=m_h, other=0.0)
        fe = tl.load(F_PTR + f_base[:, None] + idx_e[None, :] * stride_fd, mask=m_h, other=0.0).to(tl.float32)
        fo = tl.load(F_PTR + f_base[:, None] + idx_o[None, :] * stride_fd, mask=m_h, other=0.0).to(tl.float32)

        t_dtype = O_PTR.dtype.element_ty
        ce = (tl.cos(fe) * mscale).to(t_dtype).to(tl.float32)
        se = (tl.sin(fe) * mscale * sin_sign).to(t_dtype).to(tl.float32)
        co = (tl.cos(fo) * mscale).to(t_dtype).to(tl.float32)
        so = (tl.sin(fo) * mscale * sin_sign).to(t_dtype).to(tl.float32)

        xef = xe.to(tl.float32)
        xof = xo.to(tl.float32)
        if IS_BWD:
            # Exact adjoint of ye = xe*ce - xo*se, yo = xo*co + xe*so
            ye = (xef * ce + xof * so).to(t_dtype)
            yo = (xof * co - xef * se).to(t_dtype)
        else:
            ye = (xef * ce - xof * se).to(t_dtype)
            yo = (xof * co + xef * so).to(t_dtype)

        tl.store(O_PTR + o_base[:, None] + idx_e[None, :] * stride_od, ye, mask=m_h)
        tl.store(O_PTR + o_base[:, None] + idx_o[None, :] * stride_od, yo, mask=m_h)

        pass_dim = D - ROT_DIM
        if pass_dim > 0:
            for p0 in range(0, pass_dim, BLOCK_PASS):
                offs_p = ROT_DIM + p0 + tl.arange(0, BLOCK_PASS)
                m_p = s_mask[:, None] & (offs_p[None, :] < D)
                vp = tl.load(T_PTR + t_base[:, None] + offs_p[None, :] * stride_td, mask=m_p, other=0.0)
                tl.store(O_PTR + o_base[:, None] + offs_p[None, :] * stride_od, vp, mask=m_p)


def _launch_partial_rope(
    t: torch.Tensor,
    freqs: torch.Tensor,
    mscale: float,
    inverse: bool,
    rotary_interleaved: bool,
    is_bwd: bool,
) -> torch.Tensor:
    S, B, H, D = t.shape
    rot_dim = freqs.shape[-1]
    out = torch.empty((S, B, H, D), device=t.device, dtype=t.dtype)
    if S == 0 or B == 0 or H == 0:
        return out
    half = rot_dim // 2
    block_half = triton.next_power_of_2(max(1, half))
    block_s = 16
    block_pass = 128
    sin_sign = -1.0 if inverse else 1.0
    kernel = _partial_rope_interleaved_kernel if rotary_interleaved else _partial_rope_half_kernel
    grid = (triton.cdiv(S, block_s), B * H)
    stride_fb = 0 if freqs.shape[1] == 1 else freqs.stride(1)
    stride_fh = 0 if freqs.shape[2] == 1 else freqs.stride(2)
    kernel[grid](
        t,
        freqs,
        out,
        S,
        B,
        H,
        D,
        rot_dim,
        t.stride(0),
        t.stride(1),
        t.stride(2),
        t.stride(3),
        freqs.stride(0),
        stride_fb,
        stride_fh,
        freqs.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        float(mscale),
        float(sin_sign),
        IS_BWD=is_bwd,
        BLOCK_S=block_s,
        BLOCK_HALF=block_half,
        BLOCK_PASS=block_pass,
        num_warps=4,
    )
    return out


class _FusedPartialRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t: torch.Tensor, freqs: torch.Tensor, mscale: float, inverse: bool, rotary_interleaved: bool):
        out = _launch_partial_rope(t, freqs, mscale, inverse, rotary_interleaved, is_bwd=False)
        ctx.save_for_backward(freqs)
        ctx.meta = (mscale, inverse, rotary_interleaved)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (freqs,) = ctx.saved_tensors
        mscale, inverse, rotary_interleaved = ctx.meta
        dt = _launch_partial_rope(grad_out, freqs, mscale, inverse, rotary_interleaved, is_bwd=True)
        return dt, None, None, None, None


def fused_partial_rope(
    t: torch.Tensor,
    freqs: torch.Tensor,
    mscale: float = 1.0,
    inverse: bool = False,
    rotary_interleaved: bool = False,
):
    """Apply fused partial RoPE to 4D ``[S, B, H, D]`` tensor ``t`` with ``freqs [>=S, 1|B, 1|H, rot_dim]``.

    Returns ``None`` when unsupported so the caller falls back to the unfused PyTorch implementation.
    """
    if not use_fused_partial_rope():
        return None
    if not (t.is_cuda and freqs.is_cuda):
        return None
    if t.dim() != 4 or freqs.dim() != 4:
        return None
    if freqs.requires_grad:
        return None
    S, B, H, D = t.shape
    rot_dim = freqs.shape[-1]
    if rot_dim == 0 or rot_dim > D or (rot_dim % 2) != 0 or rot_dim > 512:
        return None
    if freqs.shape[0] < S or freqs.shape[1] not in (1, B) or freqs.shape[2] not in (1, H):
        return None
    return _FusedPartialRoPEFn.apply(t, freqs, float(mscale), bool(inverse), bool(rotary_interleaved))
