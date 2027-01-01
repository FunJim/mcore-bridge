# Copyright (c) ModelScope Contributors. All rights reserved.
"""Zero-recompile dynamic-T Triton kernels and packed-CP metadata cache for GatedDeltaNet.

Design invariants:
- Never specialize or autotune on sequence length ``T`` or number of blocks ``NB`` so
  variable-length ``padding_free`` microbatches trigger zero Triton recompilation.
- All weight/parameter gradient reductions use deterministic two-stage tile partial sums
  (zero global atomic contention).
- Preserve exact bf16/fp32 intermediate rounding of the unfused Megatron + TE + FLA path
  so 4-node training loss/grad_norm curves match baseline to bf16 noise (~1e-4).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

GDN_FUSED_PIPELINE_ENV = 'MCORE_BRIDGE_GDN_FUSED_PIPELINE'


def use_gdn_fused_pipeline() -> bool:
    val = os.environ.get(GDN_FUSED_PIPELINE_ENV, '1').strip().lower()
    return val not in ('0', 'false', 'no', 'off')


@dataclass
class GDNPackedMeta:
    cu_seqlens: torch.Tensor
    cu_seqlens_cpu: torch.Tensor
    seq_idx: torch.Tensor  # int32 [1, T] for native CUDA causal_conv1d_fn
    thd_perm_idx: Optional[torch.Tensor]  # int32 [T] natural -> post-cp2hp(undo=False)
    thd_perm_inv: Optional[torch.Tensor]  # int32 [T] post-cp2hp(undo=False) -> natural
    can_packed_cp_a2a: bool


def _resolve_cu_seqlens_tensor(
    cu_seqlens_padded: Optional[torch.Tensor],
    cu_seqlens_actual: Optional[torch.Tensor],
    total_seq_len: int,
    cp_size: int = 1,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], bool]:
    """Resolve cu_seqlens once per microbatch using a single CPU copy (zero repeated syncs)."""
    cu = cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens_actual
    if cu is None:
        return None, None, False
    cu = cu.reshape(-1)
    cu_cpu = cu.to(device='cpu', dtype=torch.int64)
    if cu_cpu.numel() < 2:
        return cu_seqlens_actual, None, False

    if int(cu_cpu[0].item()) != 0:
        first = int(cu_cpu[0].item())
        last = int(cu_cpu[-1].item())
        if last == total_seq_len:
            cu = torch.cat([torch.zeros(1, dtype=cu.dtype, device=cu.device), cu])
            cu_cpu = torch.cat([torch.zeros(1, dtype=torch.int64), cu_cpu])
        elif last - first == total_seq_len:
            cu = cu - cu[0]
            cu_cpu = cu_cpu - first

    seq_lens_cpu = cu_cpu[1:] - cu_cpu[:-1]
    valid = bool(int(cu_cpu[-1].item()) == total_seq_len and torch.all((seq_lens_cpu % cp_size) == 0).item())
    if not valid:
        fallback = cu_seqlens_actual
        if fallback is None:
            return None, None, False
        fallback = fallback.reshape(-1)
        fb_cpu = fallback.to(device='cpu', dtype=torch.int32)
        return fallback, fb_cpu, False

    can_packed = bool(
        cp_size > 1
        and torch.all(seq_lens_cpu >= 0).item()
        and torch.all((seq_lens_cpu % (2 * cp_size)) == 0).item()
    )
    return cu.to(dtype=torch.int32), cu_cpu.to(dtype=torch.int32), can_packed


def _build_thd_cp_a2a_perm_and_seq_idx(
    cu_seqlens: torch.Tensor,
    cp_size: int,
    t_global: int,
    build_perm: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Build causal_conv1d ``seq_idx`` (int32 [1, T]) and optional packed CP bijection."""
    cu = cu_seqlens.to(dtype=torch.long)
    positions = torch.arange(t_global, device=cu.device, dtype=torch.long)
    seq_idx_1d = torch.bucketize(positions, cu[1:], right=True)
    seq_idx = seq_idx_1d.to(dtype=torch.int32).unsqueeze(0).contiguous()

    if not build_perm or cp_size <= 1:
        return seq_idx, None, None

    t_local = t_global // cp_size
    seq_lens = torch.diff(cu)
    halves = seq_lens // (2 * cp_size)
    local_starts = cu[:-1] // cp_size
    global_starts = cu[:-1]

    half_i = halves[seq_idx_1d]
    pos_in_seq = positions - global_starts[seq_idx_1d]
    natural_chunk = pos_in_seq // half_i
    offset = pos_in_seq - natural_chunk * half_i

    lb_chunk = torch.where(
        natural_chunk < cp_size,
        2 * natural_chunk,
        4 * cp_size - 2 * natural_chunk - 1,
    )
    rank = lb_chunk // 2
    half_within_rank = lb_chunk - 2 * rank
    k = half_within_rank * half_i + offset

    idx = rank * t_local + local_starts[seq_idx_1d] + k
    inv = torch.empty_like(idx)
    inv[idx] = positions
    return seq_idx, idx.to(dtype=torch.int32).contiguous(), inv.to(dtype=torch.int32).contiguous()


def get_or_build_gdn_packed_meta(
    packed_seq_params,
    total_seq_len: int,
    cp_size: int,
) -> Optional[GDNPackedMeta]:
    """Build once per microbatch and cache on ``packed_seq_params`` for all 30 GDN layers."""
    if packed_seq_params is None:
        return None
    cu_pad = getattr(packed_seq_params, 'cu_seqlens_q_padded', None)
    cu_act = getattr(packed_seq_params, 'cu_seqlens_q', None)
    cu_src = cu_pad if cu_pad is not None else cu_act
    if cu_src is None:
        return None

    cache_key = (
        id(cu_src),
        int(cu_src.data_ptr()),
        int(getattr(cu_src, '_version', 0)),
        int(total_seq_len),
        int(cp_size),
    )
    cache = getattr(packed_seq_params, '_gdn_packed_meta_cache', None)
    if cache is not None and cache[0] == cache_key:
        return cache[1]

    cu_gpu, cu_cpu, can_packed = _resolve_cu_seqlens_tensor(cu_pad, cu_act, total_seq_len, cp_size=cp_size)
    if cu_gpu is None:
        return None

    # Only build perm when packed_seq_params is THD and all docs are divisible by 2*cp_size.
    is_thd = getattr(packed_seq_params, 'qkv_format', None) == 'thd'
    build_perm = bool(can_packed and is_thd and cp_size > 1)
    seq_idx, perm_idx, perm_inv = _build_thd_cp_a2a_perm_and_seq_idx(
        cu_gpu, cp_size, total_seq_len, build_perm=build_perm
    )
    meta = GDNPackedMeta(
        cu_seqlens=cu_gpu,
        cu_seqlens_cpu=cu_cpu,
        seq_idx=seq_idx,
        thd_perm_idx=perm_idx,
        thd_perm_inv=perm_inv,
        can_packed_cp_a2a=build_perm,
    )
    try:
        packed_seq_params._gdn_packed_meta_cache = (cache_key, meta)
    except Exception:
        pass
    return meta


# ==============================================================================
# Kernel 1: Fused Un-zigzag + Transpose (s,b,h*g -> b,s,...) + Split (qkv, z, b, a)
# ==============================================================================

@triton.jit(do_not_specialize=['T', 'B'])
def _gdn_unzigzag_split_fwd_kernel(
    IN,
    PERM_IDX,
    OUT_QKV,
    OUT_GATE,
    OUT_BETA,
    OUT_ALPHA,
    T,
    B,
    HK: tl.constexpr,
    D_QKV: tl.constexpr,
    D_Z: tl.constexpr,
    D_BA: tl.constexpr,
    G_DIM: tl.constexpr,
    HAS_PERM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_QKV: tl.constexpr,
    BLOCK_Z: tl.constexpr,
    BLOCK_BA: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // HK
    h = pid_bh - b * HK

    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    t_i64 = t_offs.to(tl.int64)

    if HAS_PERM:
        src_t = tl.load(PERM_IDX + t_i64, mask=t_mask, other=0).to(tl.int64)
    else:
        src_t = t_i64

    # IN layout: [T, B, HK * G_DIM]
    in_row_base = (src_t * B + b) * (HK * G_DIM) + h * G_DIM

    # 1) qkv -> OUT_QKV [B, T, HK * D_QKV]
    offs_qkv = tl.arange(0, BLOCK_QKV)
    m_qkv = t_mask[:, None] & (offs_qkv[None, :] < D_QKV)
    v_qkv = tl.load(IN + in_row_base[:, None] + offs_qkv[None, :], mask=m_qkv, other=0)
    out_qkv_base = (b * T + t_i64) * (HK * D_QKV) + h * D_QKV
    tl.store(OUT_QKV + out_qkv_base[:, None] + offs_qkv[None, :], v_qkv, mask=m_qkv)

    # 2) gate -> OUT_GATE [B, T, HK * D_Z]
    offs_z = tl.arange(0, BLOCK_Z)
    m_z = t_mask[:, None] & (offs_z[None, :] < D_Z)
    v_z = tl.load(IN + in_row_base[:, None] + (D_QKV + offs_z[None, :]), mask=m_z, other=0)
    out_z_base = (b * T + t_i64) * (HK * D_Z) + h * D_Z
    tl.store(OUT_GATE + out_z_base[:, None] + offs_z[None, :], v_z, mask=m_z)

    # 3) beta & alpha -> OUT_BETA, OUT_ALPHA [B, T, HK * D_BA]
    offs_ba = tl.arange(0, BLOCK_BA)
    m_ba = t_mask[:, None] & (offs_ba[None, :] < D_BA)
    v_b = tl.load(IN + in_row_base[:, None] + (D_QKV + D_Z + offs_ba[None, :]), mask=m_ba, other=0)
    v_a = tl.load(IN + in_row_base[:, None] + (D_QKV + D_Z + D_BA + offs_ba[None, :]), mask=m_ba, other=0)
    out_ba_base = (b * T + t_i64) * (HK * D_BA) + h * D_BA
    tl.store(OUT_BETA + out_ba_base[:, None] + offs_ba[None, :], v_b, mask=m_ba)
    tl.store(OUT_ALPHA + out_ba_base[:, None] + offs_ba[None, :], v_a, mask=m_ba)


@triton.jit(do_not_specialize=['T', 'B'])
def _gdn_unzigzag_split_bwd_kernel(
    DQKV,
    DGATE,
    DBETA,
    DALPHA,
    PERM_INV,
    DIN,
    T,
    B,
    HK: tl.constexpr,
    D_QKV: tl.constexpr,
    D_Z: tl.constexpr,
    D_BA: tl.constexpr,
    G_DIM: tl.constexpr,
    HAS_PERM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_QKV: tl.constexpr,
    BLOCK_Z: tl.constexpr,
    BLOCK_BA: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // HK
    h = pid_bh - b * HK

    dst_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = dst_t < T
    dst_i64 = dst_t.to(tl.int64)

    if HAS_PERM:
        src_t = tl.load(PERM_INV + dst_i64, mask=t_mask, other=0).to(tl.int64)
    else:
        src_t = dst_i64

    din_row_base = (dst_i64 * B + b) * (HK * G_DIM) + h * G_DIM

    offs_qkv = tl.arange(0, BLOCK_QKV)
    m_qkv = t_mask[:, None] & (offs_qkv[None, :] < D_QKV)
    qkv_base = (b * T + src_t) * (HK * D_QKV) + h * D_QKV
    v_qkv = tl.load(DQKV + qkv_base[:, None] + offs_qkv[None, :], mask=m_qkv, other=0)
    tl.store(DIN + din_row_base[:, None] + offs_qkv[None, :], v_qkv, mask=m_qkv)

    offs_z = tl.arange(0, BLOCK_Z)
    m_z = t_mask[:, None] & (offs_z[None, :] < D_Z)
    z_base = (b * T + src_t) * (HK * D_Z) + h * D_Z
    v_z = tl.load(DGATE + z_base[:, None] + offs_z[None, :], mask=m_z, other=0)
    tl.store(DIN + din_row_base[:, None] + (D_QKV + offs_z[None, :]), v_z, mask=m_z)

    offs_ba = tl.arange(0, BLOCK_BA)
    m_ba = t_mask[:, None] & (offs_ba[None, :] < D_BA)
    ba_base = (b * T + src_t) * (HK * D_BA) + h * D_BA
    v_b = tl.load(DBETA + ba_base[:, None] + offs_ba[None, :], mask=m_ba, other=0)
    v_a = tl.load(DALPHA + ba_base[:, None] + offs_ba[None, :], mask=m_ba, other=0)
    tl.store(DIN + din_row_base[:, None] + (D_QKV + D_Z + offs_ba[None, :]), v_b, mask=m_ba)
    tl.store(DIN + din_row_base[:, None] + (D_QKV + D_Z + D_BA + offs_ba[None, :]), v_a, mask=m_ba)


class _GDNUnzigzagSplitFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkvzba: torch.Tensor,
        perm_idx: Optional[torch.Tensor],
        perm_inv: Optional[torch.Tensor],
        num_k_heads: int,
        d_qkv: int,
        d_z: int,
        d_ba: int,
        value_head_dim: int,
    ):
        qkvzba = qkvzba.contiguous()
        T, B, C = qkvzba.shape
        g_dim = d_qkv + d_z + 2 * d_ba
        assert C == num_k_heads * g_dim, f'Expected C={num_k_heads * g_dim}, got {C}'
        has_perm = perm_idx is not None
        if has_perm:
            assert B == 1, 'Packed THD permutation requires batch == 1'
            assert perm_inv is not None

        qkv = torch.empty((B, T, num_k_heads * d_qkv), device=qkvzba.device, dtype=qkvzba.dtype)
        gate = torch.empty((B, T, num_k_heads * d_z), device=qkvzba.device, dtype=qkvzba.dtype)
        beta = torch.empty((B, T, num_k_heads * d_ba), device=qkvzba.device, dtype=qkvzba.dtype)
        alpha = torch.empty((B, T, num_k_heads * d_ba), device=qkvzba.device, dtype=qkvzba.dtype)

        BLOCK_T = 16
        BLOCK_QKV = triton.next_power_of_2(d_qkv)
        BLOCK_Z = triton.next_power_of_2(d_z)
        BLOCK_BA = triton.next_power_of_2(d_ba)
        grid = (triton.cdiv(T, BLOCK_T), B * num_k_heads)
        _gdn_unzigzag_split_fwd_kernel[grid](
            qkvzba,
            perm_idx if has_perm else qkvzba,
            qkv,
            gate,
            beta,
            alpha,
            T,
            B,
            HK=num_k_heads,
            D_QKV=d_qkv,
            D_Z=d_z,
            D_BA=d_ba,
            G_DIM=g_dim,
            HAS_PERM=has_perm,
            BLOCK_T=BLOCK_T,
            BLOCK_QKV=BLOCK_QKV,
            BLOCK_Z=BLOCK_Z,
            BLOCK_BA=BLOCK_BA,
            num_warps=4,
        )

        ctx.save_for_backward(perm_inv)
        ctx.meta = (T, B, num_k_heads, d_qkv, d_z, d_ba, g_dim, has_perm)
        return qkv, gate.view(B, T, -1, value_head_dim), beta, alpha

    @staticmethod
    def backward(ctx, dqkv, dgate, dbeta, dalpha):
        (perm_inv,) = ctx.saved_tensors
        T, B, num_k_heads, d_qkv, d_z, d_ba, g_dim, has_perm = ctx.meta
        dqkv = dqkv.contiguous()
        dgate = dgate.reshape(B, T, num_k_heads * d_z).contiguous()
        dbeta = dbeta.contiguous()
        dalpha = dalpha.contiguous()

        din = torch.empty((T, B, num_k_heads * g_dim), device=dqkv.device, dtype=dqkv.dtype)
        BLOCK_T = 16
        BLOCK_QKV = triton.next_power_of_2(d_qkv)
        BLOCK_Z = triton.next_power_of_2(d_z)
        BLOCK_BA = triton.next_power_of_2(d_ba)
        grid = (triton.cdiv(T, BLOCK_T), B * num_k_heads)
        _gdn_unzigzag_split_bwd_kernel[grid](
            dqkv,
            dgate,
            dbeta,
            dalpha,
            perm_inv if has_perm else din,
            din,
            T,
            B,
            HK=num_k_heads,
            D_QKV=d_qkv,
            D_Z=d_z,
            D_BA=d_ba,
            G_DIM=g_dim,
            HAS_PERM=has_perm,
            BLOCK_T=BLOCK_T,
            BLOCK_QKV=BLOCK_QKV,
            BLOCK_Z=BLOCK_Z,
            BLOCK_BA=BLOCK_BA,
            num_warps=4,
        )
        return din, None, None, None, None, None, None, None


def gdn_unzigzag_split(
    qkvzba: torch.Tensor,
    perm_idx: Optional[torch.Tensor],
    perm_inv: Optional[torch.Tensor],
    num_k_heads: int,
    d_qkv: int,
    d_z: int,
    d_ba: int,
    value_head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _GDNUnzigzagSplitFn.apply(
        qkvzba, perm_idx, perm_inv, num_k_heads, d_qkv, d_z, d_ba, value_head_dim
    )


# ==============================================================================
# Kernel 2: Fused Post-Conv Prep (split q/k/v + L2Norm(q,k) + g + beta sigmoid)
#           Outputs native-GVA q,k [B,T,Hk,Dk] and v [B,T,Hv,Dv] (NO repeat!)
# ==============================================================================

@triton.jit(do_not_specialize=['T', 'B'])
def _gdn_post_conv_prep_fwd_kernel(
    QKV,
    ALPHA,
    BETA,
    A_LOG,
    DT_BIAS,
    OUT_Q,
    OUT_K,
    OUT_V,
    Q_RSTD,
    K_RSTD,
    OUT_G,
    OUT_BETA,
    T,
    B,
    L2_EPS,
    HK: tl.constexpr,
    REPEAT: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    USE_L2NORM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_DK: tl.constexpr,
    BLOCK_DV_ALL: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // HK
    h = pid_bh - b * HK

    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    bt_i64 = (b * T + t_offs).to(tl.int64)

    QKV_PER_KH: tl.constexpr = 2 * DK + REPEAT * DV
    DV_PER_KH: tl.constexpr = REPEAT * DV
    qkv_base = bt_i64 * (HK * QKV_PER_KH) + h * QKV_PER_KH

    offs_dk = tl.arange(0, BLOCK_DK)
    m_dk = t_mask[:, None] & (offs_dk[None, :] < DK)

    # Load Q and K
    q_raw = tl.load(QKV + qkv_base[:, None] + offs_dk[None, :], mask=m_dk, other=0.0)
    k_raw = tl.load(QKV + qkv_base[:, None] + (DK + offs_dk[None, :]), mask=m_dk, other=0.0)

    qk_out_base = (bt_i64 * HK + h) * DK
    if USE_L2NORM:
        q_f32 = q_raw.to(tl.float32)
        q_r = 1.0 / tl.sqrt(tl.sum(q_f32 * q_f32, axis=1) + L2_EPS)
        q_out = (q_f32 * q_r[:, None]).to(OUT_Q.dtype.element_ty)

        k_f32 = k_raw.to(tl.float32)
        k_r = 1.0 / tl.sqrt(tl.sum(k_f32 * k_f32, axis=1) + L2_EPS)
        k_out = (k_f32 * k_r[:, None]).to(OUT_K.dtype.element_ty)

        rstd_base = bt_i64 * HK + h
        tl.store(Q_RSTD + rstd_base, q_r, mask=t_mask)
        tl.store(K_RSTD + rstd_base, k_r, mask=t_mask)
    else:
        q_out = q_raw
        k_out = k_raw

    tl.store(OUT_Q + qk_out_base[:, None] + offs_dk[None, :], q_out, mask=m_dk)
    tl.store(OUT_K + qk_out_base[:, None] + offs_dk[None, :], k_out, mask=m_dk)

    # Copy V -> [B, T, HK * REPEAT, DV]
    offs_dv = tl.arange(0, BLOCK_DV_ALL)
    m_dv = t_mask[:, None] & (offs_dv[None, :] < DV_PER_KH)
    v_val = tl.load(QKV + qkv_base[:, None] + (2 * DK + offs_dv[None, :]), mask=m_dv, other=0.0)
    v_out_base = bt_i64 * (HK * DV_PER_KH) + h * DV_PER_KH
    tl.store(OUT_V + v_out_base[:, None] + offs_dv[None, :], v_val, mask=m_dv)

    # Compute g = -exp(A_log) * softplus(alpha + dt_bias) [fp32] and beta = sigmoid(beta) [beta.dtype]
    offs_r = tl.arange(0, BLOCK_R)
    m_r = offs_r < REPEAT
    m_tr = t_mask[:, None] & m_r[None, :]
    ba_base = bt_i64 * (HK * REPEAT) + h * REPEAT
    a_val = tl.load(ALPHA + ba_base[:, None] + offs_r[None, :], mask=m_tr, other=0.0).to(tl.float32)
    b_val = tl.load(BETA + ba_base[:, None] + offs_r[None, :], mask=m_tr, other=0.0).to(tl.float32)
    a_log = tl.load(A_LOG + h * REPEAT + offs_r, mask=m_r, other=0.0).to(tl.float32)
    dt_b = tl.load(DT_BIAS + h * REPEAT + offs_r, mask=m_r, other=0.0).to(tl.float32)

    x_g = a_val + dt_b[None, :]
    # Exact PyTorch F.softplus(beta=1, threshold=20)
    sp = tl.where(x_g > 20.0, x_g, tl.log(1.0 + tl.exp(x_g)))
    g_out = -tl.exp(a_log[None, :]) * sp
    beta_out = tl.sigmoid(b_val).to(OUT_BETA.dtype.element_ty)

    tl.store(OUT_G + ba_base[:, None] + offs_r[None, :], g_out, mask=m_tr)
    tl.store(OUT_BETA + ba_base[:, None] + offs_r[None, :], beta_out, mask=m_tr)


@triton.jit(do_not_specialize=['T', 'B'])
def _gdn_post_conv_prep_bwd_kernel(
    Q_NORM,
    Q_RSTD,
    K_NORM,
    K_RSTD,
    ALPHA,
    BETA_OUT,
    A_LOG,
    DT_BIAS,
    DQ_IN,
    DK_IN,
    DV_IN,
    DG,
    DBETA_OUT,
    DQKV,
    DALPHA,
    DBETA,
    PARTIAL_DA_LOG,
    PARTIAL_DDT_BIAS,
    T,
    B,
    NUM_TILES,
    HK: tl.constexpr,
    REPEAT: tl.constexpr,
    DK_DIM: tl.constexpr,
    DV_DIM: tl.constexpr,
    USE_L2NORM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_DK: tl.constexpr,
    BLOCK_DV_ALL: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // HK
    h = pid_bh - b * HK

    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    bt_i64 = (b * T + t_offs).to(tl.int64)

    QKV_PER_KH: tl.constexpr = 2 * DK_DIM + REPEAT * DV_DIM
    DV_PER_KH: tl.constexpr = REPEAT * DV_DIM
    qkv_base = bt_i64 * (HK * QKV_PER_KH) + h * QKV_PER_KH

    offs_dk = tl.arange(0, BLOCK_DK)
    m_dk = t_mask[:, None] & (offs_dk[None, :] < DK_DIM)
    qk_base = (bt_i64 * HK + h) * DK_DIM

    dq_in = tl.load(DQ_IN + qk_base[:, None] + offs_dk[None, :], mask=m_dk, other=0.0)
    dk_in = tl.load(DK_IN + qk_base[:, None] + offs_dk[None, :], mask=m_dk, other=0.0)

    if USE_L2NORM:
        rstd_base = bt_i64 * HK + h
        q_y = tl.load(Q_NORM + qk_base[:, None] + offs_dk[None, :], mask=m_dk, other=0.0).to(tl.float32)
        q_r = tl.load(Q_RSTD + rstd_base, mask=t_mask, other=0.0).to(tl.float32)
        dq_f = dq_in.to(tl.float32)
        dq_dot = tl.sum(dq_f * q_y, axis=1)
        dq_out = (dq_f * q_r[:, None] - (dq_dot * q_r)[:, None] * q_y).to(DQKV.dtype.element_ty)

        k_y = tl.load(K_NORM + qk_base[:, None] + offs_dk[None, :], mask=m_dk, other=0.0).to(tl.float32)
        k_r = tl.load(K_RSTD + rstd_base, mask=t_mask, other=0.0).to(tl.float32)
        dk_f = dk_in.to(tl.float32)
        dk_dot = tl.sum(dk_f * k_y, axis=1)
        dk_out = (dk_f * k_r[:, None] - (dk_dot * k_r)[:, None] * k_y).to(DQKV.dtype.element_ty)
    else:
        dq_out = dq_in
        dk_out = dk_in

    tl.store(DQKV + qkv_base[:, None] + offs_dk[None, :], dq_out, mask=m_dk)
    tl.store(DQKV + qkv_base[:, None] + (DK_DIM + offs_dk[None, :]), dk_out, mask=m_dk)

    offs_dv = tl.arange(0, BLOCK_DV_ALL)
    m_dv = t_mask[:, None] & (offs_dv[None, :] < DV_PER_KH)
    v_base = bt_i64 * (HK * DV_PER_KH) + h * DV_PER_KH
    dv_val = tl.load(DV_IN + v_base[:, None] + offs_dv[None, :], mask=m_dv, other=0.0)
    tl.store(DQKV + qkv_base[:, None] + (2 * DK_DIM + offs_dv[None, :]), dv_val, mask=m_dv)

    # Gate & beta backward + deterministic tile-reduced dA_log & ddt_bias
    offs_r = tl.arange(0, BLOCK_R)
    m_r = offs_r < REPEAT
    m_tr = t_mask[:, None] & m_r[None, :]
    ba_base = bt_i64 * (HK * REPEAT) + h * REPEAT

    a_val = tl.load(ALPHA + ba_base[:, None] + offs_r[None, :], mask=m_tr, other=0.0).to(tl.float32)
    b_out = tl.load(BETA_OUT + ba_base[:, None] + offs_r[None, :], mask=m_tr, other=0.0).to(tl.float32)
    dg_val = tl.load(DG + ba_base[:, None] + offs_r[None, :], mask=m_tr, other=0.0).to(tl.float32)
    db_out = tl.load(DBETA_OUT + ba_base[:, None] + offs_r[None, :], mask=m_tr, other=0.0).to(tl.float32)
    a_log = tl.load(A_LOG + h * REPEAT + offs_r, mask=m_r, other=0.0).to(tl.float32)
    dt_b = tl.load(DT_BIAS + h * REPEAT + offs_r, mask=m_r, other=0.0).to(tl.float32)

    neg_exp_a = -tl.exp(a_log[None, :])
    x_g = a_val + dt_b[None, :]
    sp = tl.where(x_g > 20.0, x_g, tl.log(1.0 + tl.exp(x_g)))
    sig_x = tl.where(x_g > 20.0, 1.0, tl.sigmoid(x_g))

    dx_g = dg_val * neg_exp_a * sig_x
    dx_g_masked = tl.where(m_tr, dx_g, 0.0)
    da_log_elem = tl.where(m_tr, dg_val * neg_exp_a * sp, 0.0)

    db_in = db_out * b_out * (1.0 - b_out)

    tl.store(DALPHA + ba_base[:, None] + offs_r[None, :], dx_g.to(DALPHA.dtype.element_ty), mask=m_tr)
    tl.store(DBETA + ba_base[:, None] + offs_r[None, :], db_in.to(DBETA.dtype.element_ty), mask=m_tr)

    p_base = (pid_t * (B * HK) + pid_bh).to(tl.int64) * REPEAT
    tl.store(PARTIAL_DA_LOG + p_base + offs_r, tl.sum(da_log_elem, axis=0), mask=m_r)
    tl.store(PARTIAL_DDT_BIAS + p_base + offs_r, tl.sum(dx_g_masked, axis=0), mask=m_r)


class _GDNPostConvPrepFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        num_k_heads: int,
        num_v_heads: int,
        dk: int,
        dv: int,
        use_qk_l2norm: bool,
        l2norm_eps: float = 1e-6,
    ):
        qkv = qkv.contiguous()
        alpha = alpha.contiguous()
        beta = beta.contiguous()
        A_log_c = A_log.contiguous()
        dt_bias_c = dt_bias.contiguous()

        B, T, _ = qkv.shape
        repeat = num_v_heads // num_k_heads
        assert num_v_heads == num_k_heads * repeat

        out_q = torch.empty((B, T, num_k_heads, dk), device=qkv.device, dtype=qkv.dtype)
        out_k = torch.empty((B, T, num_k_heads, dk), device=qkv.device, dtype=qkv.dtype)
        out_v = torch.empty((B, T, num_v_heads, dv), device=qkv.device, dtype=qkv.dtype)
        out_g = torch.empty((B, T, num_v_heads), device=qkv.device, dtype=torch.float32)
        out_beta = torch.empty((B, T, num_v_heads), device=beta.device, dtype=beta.dtype)

        if use_qk_l2norm:
            q_rstd = torch.empty((B, T, num_k_heads), device=qkv.device, dtype=torch.float32)
            k_rstd = torch.empty((B, T, num_k_heads), device=qkv.device, dtype=torch.float32)
        else:
            q_rstd = out_g
            k_rstd = out_g

        BLOCK_T = 32
        BLOCK_DK = triton.next_power_of_2(dk)
        BLOCK_DV_ALL = triton.next_power_of_2(repeat * dv)
        BLOCK_R = triton.next_power_of_2(repeat)
        grid = (triton.cdiv(T, BLOCK_T), B * num_k_heads)
        _gdn_post_conv_prep_fwd_kernel[grid](
            qkv,
            alpha,
            beta,
            A_log_c,
            dt_bias_c,
            out_q,
            out_k,
            out_v,
            q_rstd,
            k_rstd,
            out_g,
            out_beta,
            T,
            B,
            float(l2norm_eps),
            HK=num_k_heads,
            REPEAT=repeat,
            DK=dk,
            DV=dv,
            USE_L2NORM=use_qk_l2norm,
            BLOCK_T=BLOCK_T,
            BLOCK_DK=BLOCK_DK,
            BLOCK_DV_ALL=BLOCK_DV_ALL,
            BLOCK_R=BLOCK_R,
            num_warps=4,
        )

        ctx.save_for_backward(
            out_q if use_qk_l2norm else None,
            q_rstd if use_qk_l2norm else None,
            out_k if use_qk_l2norm else None,
            k_rstd if use_qk_l2norm else None,
            alpha,
            out_beta,
            A_log_c,
            dt_bias_c,
        )
        ctx.meta = (B, T, num_k_heads, num_v_heads, repeat, dk, dv, use_qk_l2norm, qkv.dtype, A_log.dtype, dt_bias.dtype)
        return out_q, out_k, out_v, out_g, out_beta

    @staticmethod
    def backward(ctx, dq, dk, dv, dg, dbeta_out):
        q_norm, q_rstd, k_norm, k_rstd, alpha, beta_out, A_log_c, dt_bias_c = ctx.saved_tensors
        B, T, num_k_heads, num_v_heads, repeat, dk_dim, dv_dim, use_qk_l2norm, qkv_dtype, a_dtype, dt_dtype = ctx.meta

        dq = dq.contiguous()
        dk = dk.contiguous()
        dv = dv.contiguous()
        dg = dg.contiguous()
        dbeta_out = dbeta_out.contiguous()

        qkv_per_kh = 2 * dk_dim + repeat * dv_dim
        dqkv = torch.empty((B, T, num_k_heads * qkv_per_kh), device=dq.device, dtype=qkv_dtype)
        dalpha = torch.empty((B, T, num_v_heads), device=alpha.device, dtype=alpha.dtype)
        dbeta = torch.empty((B, T, num_v_heads), device=beta_out.device, dtype=beta_out.dtype)

        BLOCK_T = 32
        num_tiles = triton.cdiv(T, BLOCK_T)
        partial_da_log = torch.empty((num_tiles, B, num_k_heads, repeat), device=dq.device, dtype=torch.float32)
        partial_ddt_bias = torch.empty((num_tiles, B, num_k_heads, repeat), device=dq.device, dtype=torch.float32)

        BLOCK_DK = triton.next_power_of_2(dk_dim)
        BLOCK_DV_ALL = triton.next_power_of_2(repeat * dv_dim)
        BLOCK_R = triton.next_power_of_2(repeat)
        grid = (num_tiles, B * num_k_heads)
        _gdn_post_conv_prep_bwd_kernel[grid](
            q_norm if use_qk_l2norm else dq,
            q_rstd if use_qk_l2norm else dq,
            k_norm if use_qk_l2norm else dk,
            k_rstd if use_qk_l2norm else dk,
            alpha,
            beta_out,
            A_log_c,
            dt_bias_c,
            dq,
            dk,
            dv,
            dg,
            dbeta_out,
            dqkv,
            dalpha,
            dbeta,
            partial_da_log,
            partial_ddt_bias,
            T,
            B,
            num_tiles,
            HK=num_k_heads,
            REPEAT=repeat,
            DK_DIM=dk_dim,
            DV_DIM=dv_dim,
            USE_L2NORM=use_qk_l2norm,
            BLOCK_T=BLOCK_T,
            BLOCK_DK=BLOCK_DK,
            BLOCK_DV_ALL=BLOCK_DV_ALL,
            BLOCK_R=BLOCK_R,
            num_warps=4,
        )

        dA_log = partial_da_log.sum(dim=(0, 1)).reshape(num_v_heads).to(dtype=a_dtype)
        ddt_bias = partial_ddt_bias.sum(dim=(0, 1)).reshape(num_v_heads).to(dtype=dt_dtype)
        return dqkv, dalpha, dbeta, dA_log, ddt_bias, None, None, None, None, None, None


def gdn_post_conv_prep(
    qkv: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    dk: int,
    dv: int,
    use_qk_l2norm: bool,
    l2norm_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _GDNPostConvPrepFn.apply(
        qkv, alpha, beta, A_log, dt_bias, num_k_heads, num_v_heads, dk, dv, use_qk_l2norm, l2norm_eps
    )


# ==============================================================================
# Kernel 3: Zero-Recompile Fused Gated Output RMSNorm + Transpose + CP Repack
# ==============================================================================

@triton.jit(do_not_specialize=['T', 'B'])
def _gdn_gated_norm_repack_fwd_kernel(
    X,
    GATE,
    W,
    PERM_INV,
    OUT,
    RSTD,
    T,
    B,
    EPS,
    HV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    USE_SIGMOID_GATE: tl.constexpr,
    HAS_PERM: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // HV
    h = pid_bh - b * HV

    dst_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = dst_t < T
    dst_i64 = dst_t.to(tl.int64)

    if HAS_PERM:
        src_t = tl.load(PERM_INV + dst_i64, mask=t_mask, other=0).to(tl.int64)
    else:
        src_t = dst_i64

    offs_d = tl.arange(0, BLOCK_D)
    m_d = offs_d < D
    m_td = t_mask[:, None] & m_d[None, :]

    in_row = (b * T + src_t) * HV + h
    x_val = tl.load(X + in_row[:, None] * D + offs_d[None, :], mask=m_td, other=0.0).to(tl.float32)
    g_val = tl.load(GATE + in_row[:, None] * D + offs_d[None, :], mask=m_td, other=0.0).to(tl.float32)
    w_val = tl.load(W + offs_d, mask=m_d, other=0.0).to(tl.float32)
    w_eff = (w_val + 1.0) if ZERO_CENTERED else w_val

    mean_sq = tl.sum(x_val * x_val, axis=1) / D
    rstd = tl.rsqrt(mean_sq + EPS)
    # Match TE RMSNorm bf16 output quantization prior to fp32 gate activation
    y_norm_q = (x_val * rstd[:, None] * w_eff[None, :]).to(OUT.dtype.element_ty).to(tl.float32)
    sig_g = tl.sigmoid(g_val)
    act_g = sig_g if USE_SIGMOID_GATE else (g_val * sig_g)
    out_val = (y_norm_q * act_g).to(OUT.dtype.element_ty)

    # OUT layout: [T, B, HV * D] (ready for hp2cp A2A!)
    out_row = (dst_i64 * B + b) * HV + h
    tl.store(OUT + out_row[:, None] * D + offs_d[None, :], out_val, mask=m_td)
    tl.store(RSTD + in_row, rstd, mask=t_mask)


@triton.jit(do_not_specialize=['T', 'B'])
def _gdn_gated_norm_repack_bwd_kernel(
    X,
    GATE,
    W,
    RSTD,
    PERM_IDX,
    DOUT,
    DX,
    DGATE,
    PARTIAL_DW,
    T,
    B,
    HV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    USE_SIGMOID_GATE: tl.constexpr,
    HAS_PERM: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // HV
    h = pid_bh - b * HV

    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    t_i64 = t_offs.to(tl.int64)

    if HAS_PERM:
        dout_t = tl.load(PERM_IDX + t_i64, mask=t_mask, other=0).to(tl.int64)
    else:
        dout_t = t_i64

    offs_d = tl.arange(0, BLOCK_D)
    m_d = offs_d < D
    m_td = t_mask[:, None] & m_d[None, :]

    in_row = (b * T + t_i64) * HV + h
    dout_row = (dout_t * B + b) * HV + h

    x_val = tl.load(X + in_row[:, None] * D + offs_d[None, :], mask=m_td, other=0.0).to(tl.float32)
    g_val = tl.load(GATE + in_row[:, None] * D + offs_d[None, :], mask=m_td, other=0.0).to(tl.float32)
    dy_val = tl.load(DOUT + dout_row[:, None] * D + offs_d[None, :], mask=m_td, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD + in_row, mask=t_mask, other=0.0).to(tl.float32)
    w_val = tl.load(W + offs_d, mask=m_d, other=0.0).to(tl.float32)
    w_eff = (w_val + 1.0) if ZERO_CENTERED else w_val

    sig_g = tl.sigmoid(g_val)
    act_g = sig_g if USE_SIGMOID_GATE else (g_val * sig_g)
    d_act_g = (sig_g * (1.0 - sig_g)) if USE_SIGMOID_GATE else (sig_g * (1.0 + g_val * (1.0 - sig_g)))

    x_hat = x_val * rstd[:, None]
    y_norm_q = (x_hat * w_eff[None, :]).to(DOUT.dtype.element_ty).to(tl.float32)

    dg = (dy_val * y_norm_q * d_act_g).to(DGATE.dtype.element_ty)
    tl.store(DGATE + in_row[:, None] * D + offs_d[None, :], dg, mask=m_td)

    dy_norm = tl.where(m_td, dy_val * act_g, 0.0)
    dw_tile = tl.sum(dy_norm * x_hat, axis=0)

    dyw = dy_norm * w_eff[None, :]
    dot = tl.sum(dyw * x_hat, axis=1) / D
    dx = (rstd[:, None] * (dyw - x_hat * dot[:, None])).to(DX.dtype.element_ty)
    tl.store(DX + in_row[:, None] * D + offs_d[None, :], dx, mask=m_td)

    # Reduce across B*HV*num_tiles deterministically (zero global atomics)
    p_idx = (pid_t * (B * HV) + pid_bh).to(tl.int64) * D
    tl.store(PARTIAL_DW + p_idx + offs_d, dw_tile, mask=m_d)


class _GDNGatedNormRepackFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        zero_centered_gamma: bool,
        use_sigmoid_gate: bool,
        perm_idx: Optional[torch.Tensor],
        perm_inv: Optional[torch.Tensor],
    ):
        x = x.contiguous()
        gate = gate.contiguous()
        weight_c = weight.contiguous()
        B, T, HV, D = x.shape
        has_perm = perm_inv is not None
        if has_perm:
            assert B == 1, 'Packed THD repack requires batch == 1'
            assert perm_idx is not None

        out = torch.empty((T, B, HV * D), device=x.device, dtype=x.dtype)
        rstd = torch.empty((B, T, HV), device=x.device, dtype=torch.float32)

        BLOCK_T = 32
        BLOCK_D = triton.next_power_of_2(D)
        grid = (triton.cdiv(T, BLOCK_T), B * HV)
        _gdn_gated_norm_repack_fwd_kernel[grid](
            x,
            gate,
            weight_c,
            perm_inv if has_perm else out,
            out,
            rstd,
            T,
            B,
            float(eps),
            HV=HV,
            D=D,
            BLOCK_D=BLOCK_D,
            BLOCK_T=BLOCK_T,
            ZERO_CENTERED=zero_centered_gamma,
            USE_SIGMOID_GATE=use_sigmoid_gate,
            HAS_PERM=has_perm,
            num_warps=4,
        )
        ctx.save_for_backward(x, gate, weight_c, rstd, perm_idx)
        ctx.meta = (B, T, HV, D, zero_centered_gamma, use_sigmoid_gate, has_perm, weight.dtype)
        return out

    @staticmethod
    def backward(ctx, dout):
        x, gate, weight_c, rstd, perm_idx = ctx.saved_tensors
        B, T, HV, D, zero_centered_gamma, use_sigmoid_gate, has_perm, w_dtype = ctx.meta
        dout = dout.contiguous()

        dx = torch.empty_like(x)
        dgate = torch.empty_like(gate)

        BLOCK_T = 32
        num_tiles = triton.cdiv(T, BLOCK_T)
        partial_dw = torch.empty((num_tiles * B * HV, D), device=x.device, dtype=torch.float32)

        BLOCK_D = triton.next_power_of_2(D)
        grid = (num_tiles, B * HV)
        _gdn_gated_norm_repack_bwd_kernel[grid](
            x,
            gate,
            weight_c,
            rstd,
            perm_idx if has_perm else dout,
            dout,
            dx,
            dgate,
            partial_dw,
            T,
            B,
            HV=HV,
            D=D,
            BLOCK_D=BLOCK_D,
            BLOCK_T=BLOCK_T,
            ZERO_CENTERED=zero_centered_gamma,
            USE_SIGMOID_GATE=use_sigmoid_gate,
            HAS_PERM=has_perm,
            num_warps=4,
        )
        dw = partial_dw.sum(dim=0).to(dtype=w_dtype)
        return dx, dgate, dw, None, None, None, None, None


def gdn_gated_norm_repack(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    zero_centered_gamma: bool,
    use_sigmoid_gate: bool = False,
    perm_idx: Optional[torch.Tensor] = None,
    perm_inv: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return _GDNGatedNormRepackFn.apply(
        x, gate, weight, eps, zero_centered_gamma, use_sigmoid_gate, perm_idx, perm_inv
    )
