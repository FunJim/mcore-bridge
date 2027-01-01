# Vendored from radixark/miles: miles/kernels/attention/qsa/block_sparse_attention.py (24bd5fb716).
# Local change only: int64 tile addressing in the kernels (256K bitmaps exceed 2 GiB).
"""Tensor-core QSA sparse attention for training: forward + backward.

Same semantics as ``qsa_sparse_attn.py`` -- each query attends exactly the tokens in
its selection row -- but it walks key tiles with ``tl.dot`` and masks each (query, key)
pair to the query's selection, skipping tiles no query in the tile selected. The result
is exact: block-granular membership is a superset of the row, and ``lo``/``hi`` (the
inclusive key range, sequence start .. query position) removes the extra tokens.
"""

from __future__ import annotations

import os
import torch
import triton
import triton.language as tl
from dataclasses import dataclass
from torch import Tensor


def use_qsa_direct_block_kernel() -> bool:
    return os.environ.get('QSA_DIRECT_BLOCK_KERNEL', '1') not in ('0', 'false', 'False')


def use_qsa_core_v2() -> bool:
    return os.environ.get('MCORE_BRIDGE_QSA_CORE_V2', '1') not in ('0', 'false', 'False')


@triton.jit
def _qsa_bs_fwd_kernel(
    Q,
    K,
    V,
    SEL,
    LO,
    HI,
    BLKBASE,
    TOKBASE,
    KLIST,
    KCNT,
    OUT,
    LSE,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_st,
    stride_kl,
    stride_ot,
    stride_oh,
    T,
    TK,
    NB,
    scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLK: tl.constexpr,
    BITPACKED: tl.constexpr = False,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    kv_head = pid_h // GROUP

    offs_q = pid_t * BQ + tl.arange(0, BQ)
    offs_d = tl.arange(0, D)
    q_mask = offs_q < T

    q = tl.load(
        Q + offs_q[:, None] * stride_qt + pid_h * stride_qh + offs_d[None, :],
        mask=q_mask[:, None],
        other=0.0,
    )
    lo = tl.load(LO + offs_q, mask=q_mask, other=0)
    hi = tl.load(HI + offs_q, mask=q_mask, other=-1)
    blk_base = tl.load(BLKBASE + offs_q, mask=q_mask, other=0)
    tok_base = tl.load(TOKBASE + offs_q, mask=q_mask, other=0)

    m_i = tl.full((BQ, ), float('-inf'), tl.float32)
    l_i = tl.zeros((BQ, ), tl.float32)
    acc = tl.zeros((BQ, D), tl.float32)

    # the tile list is the union over the tile's queries; per-query exactness comes from the mask
    n_tiles = tl.load(KCNT + pid_t)
    for i in range(0, n_tiles):
        kt = tl.load(KLIST + pid_t * stride_kl + i).to(tl.int64)
        offs_k = kt * BK + tl.arange(0, BK)
        k_in = offs_k < TK

        # per-token block lookup: a packed sequence's blocks start at its own first token,
        # which need not be a multiple of BLK
        blk = blk_base[:, None] + (offs_k[None, :] - tok_base[:, None]) // BLK
        if BITPACKED:
            sel_word = tl.load(
                SEL + offs_q[:, None] * stride_st + (blk >> 5),
                mask=q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
                other=0,
            )
            sel = (sel_word >> (blk & 31)) & 1
        else:
            sel = tl.load(
                SEL + offs_q[:, None] * stride_st + blk,
                mask=q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
                other=0,
            )
        ok = (sel != 0) & (offs_k[None, :] <= hi[:, None]) & (offs_k[None, :] >= lo[:, None]) & k_in[None, :]

        k_tile = tl.load(
            K + offs_k[:, None] * stride_kt + kv_head * stride_kh + offs_d[None, :],
            mask=k_in[:, None],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k_tile)) * scale
        s = tl.where(ok, s, float('-inf'))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_use = tl.where(m_new == float('-inf'), 0.0, m_new)
        p = tl.exp(s - m_use[:, None])
        p = tl.where(ok, p, 0.0)
        alpha = tl.where(m_i == float('-inf'), 0.0, tl.exp(m_i - m_use))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_tile = tl.load(
            V + offs_k[:, None] * stride_vt + kv_head * stride_vh + offs_d[None, :],
            mask=k_in[:, None],
            other=0.0,
        )
        acc += tl.dot(p.to(v_tile.dtype), v_tile)
        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    out = acc / l_safe[:, None]
    tl.store(
        OUT + offs_q[:, None] * stride_ot + pid_h * stride_oh + offs_d[None, :],
        out,
        mask=q_mask[:, None],
    )
    lse = tl.where(m_i == float('-inf'), float('-inf'), m_i + tl.log(l_safe))
    tl.store(LSE + pid_h * T + offs_q, lse, mask=q_mask)


@triton.jit
def _qsa_bs_dq_kernel(
    Q,
    K,
    V,
    SEL,
    LO,
    HI,
    BLKBASE,
    TOKBASE,
    KLIST,
    KCNT,
    OUT,
    LSE,
    DO,
    DQ,
    DELTA,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_st,
    stride_kl,
    stride_ot,
    stride_oh,
    T,
    TK,
    NB,
    scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLK: tl.constexpr,
    BITPACKED: tl.constexpr = False,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    kv_head = pid_h // GROUP

    offs_q = pid_t * BQ + tl.arange(0, BQ)
    offs_d = tl.arange(0, D)
    q_mask = offs_q < T

    q = tl.load(Q + offs_q[:, None] * stride_qt + pid_h * stride_qh + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    do = tl.load(
        DO + offs_q[:, None] * stride_ot + pid_h * stride_oh + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    lse = tl.load(LSE + pid_h * T + offs_q, mask=q_mask, other=0.0)
    delta = tl.load(DELTA + pid_h * T + offs_q, mask=q_mask, other=0.0)
    lse_safe = tl.where(lse == float('-inf'), 0.0, lse)
    alive = lse != float('-inf')

    lo = tl.load(LO + offs_q, mask=q_mask, other=0)
    hi = tl.load(HI + offs_q, mask=q_mask, other=-1)
    blk_base = tl.load(BLKBASE + offs_q, mask=q_mask, other=0)
    tok_base = tl.load(TOKBASE + offs_q, mask=q_mask, other=0)

    dq = tl.zeros((BQ, D), tl.float32)
    n_tiles = tl.load(KCNT + pid_t)
    for i in range(0, n_tiles):
        kt = tl.load(KLIST + pid_t * stride_kl + i).to(tl.int64)
        offs_k = kt * BK + tl.arange(0, BK)
        k_in = offs_k < TK

        # per-token block lookup, as in the forward kernel
        blk = blk_base[:, None] + (offs_k[None, :] - tok_base[:, None]) // BLK
        if BITPACKED:
            sel_word = tl.load(
                SEL + offs_q[:, None] * stride_st + (blk >> 5),
                mask=q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
                other=0,
            )
            sel = (sel_word >> (blk & 31)) & 1
        else:
            sel = tl.load(
                SEL + offs_q[:, None] * stride_st + blk,
                mask=q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
                other=0,
            )
        ok = ((sel != 0)
              & (offs_k[None, :] <= hi[:, None])
              & (offs_k[None, :] >= lo[:, None])
              & k_in[None, :]
              & alive[:, None])

        k_tile = tl.load(
            K + offs_k[:, None] * stride_kt + kv_head * stride_kh + offs_d[None, :], mask=k_in[:, None], other=0.0)
        v_tile = tl.load(
            V + offs_k[:, None] * stride_vt + kv_head * stride_vh + offs_d[None, :], mask=k_in[:, None], other=0.0)

        s = tl.dot(q, tl.trans(k_tile)) * scale
        p = tl.exp(s - lse_safe[:, None])
        p = tl.where(ok, p, 0.0)

        dp = tl.dot(do, tl.trans(v_tile))
        ds = (p * (dp - delta[:, None]) * scale).to(k_tile.dtype)

        dq += tl.dot(ds, k_tile)

    tl.store(DQ + offs_q[:, None] * stride_qt + pid_h * stride_qh + offs_d[None, :], dq, mask=q_mask[:, None])


@triton.jit
def _qsa_bs_dkdv_kernel(
    Q,
    K,
    V,
    SEL,
    LO,
    HI,
    BLKBASE,
    TOKBASE,
    QLIST,
    QCNT,
    LSE,
    DO,
    DELTA,
    DK,
    DV,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_st,
    stride_ql,
    stride_ot,
    stride_oh,
    T,
    TK,
    NB,
    scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLK: tl.constexpr,
    BITPACKED: tl.constexpr = False,
):
    """dK/dV keyed on the key tile, so nothing needs atomics.

    Launched per KV head: the ``GROUP`` query heads sharing a KV head are summed here,
    since separate programs would overwrite each other's dK/dV.
    """
    pid_k = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)

    offs_k = pid_k * BK + tl.arange(0, BK)
    offs_d = tl.arange(0, D)
    k_in = offs_k < TK

    k_tile = tl.load(
        K + offs_k[:, None] * stride_kt + kv_head * stride_kh + offs_d[None, :], mask=k_in[:, None], other=0.0)
    v_tile = tl.load(
        V + offs_k[:, None] * stride_vt + kv_head * stride_vh + offs_d[None, :], mask=k_in[:, None], other=0.0)
    dk = tl.zeros((BK, D), tl.float32)
    dv = tl.zeros((BK, D), tl.float32)

    n_q = tl.load(QCNT + pid_k)
    for i in range(0, n_q):
        qt = tl.load(QLIST + pid_k * stride_ql + i).to(tl.int64)
        offs_q = qt * BQ + tl.arange(0, BQ)
        q_mask = offs_q < T
        lo = tl.load(LO + offs_q, mask=q_mask, other=0)
        hi = tl.load(HI + offs_q, mask=q_mask, other=-1)
        blk_base = tl.load(BLKBASE + offs_q, mask=q_mask, other=0)
        tok_base = tl.load(TOKBASE + offs_q, mask=q_mask, other=0)

        blk = blk_base[:, None] + (offs_k[None, :] - tok_base[:, None]) // BLK
        if BITPACKED:
            sel_word = tl.load(
                SEL + offs_q[:, None] * stride_st + (blk >> 5),
                mask=q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
                other=0,
            )
            sel = (sel_word >> (blk & 31)) & 1
        else:
            sel = tl.load(
                SEL + offs_q[:, None] * stride_st + blk,
                mask=q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
                other=0,
            )
        ok = ((sel != 0)
              & (offs_k[None, :] <= hi[:, None])
              & (offs_k[None, :] >= lo[:, None])
              & k_in[None, :]
              & q_mask[:, None])

        for gh in range(0, GROUP):
            qh = kv_head * GROUP + gh
            q = tl.load(
                Q + offs_q[:, None] * stride_qt + qh * stride_qh + offs_d[None, :],
                mask=q_mask[:, None],
                other=0.0,
            )
            do = tl.load(
                DO + offs_q[:, None] * stride_ot + qh * stride_oh + offs_d[None, :],
                mask=q_mask[:, None],
                other=0.0,
            )
            lse = tl.load(LSE + qh * T + offs_q, mask=q_mask, other=0.0)
            delta = tl.load(DELTA + qh * T + offs_q, mask=q_mask, other=0.0)
            okh = ok & (lse[:, None] != float('-inf'))

            lse_safe = tl.where(lse == float('-inf'), 0.0, lse)
            sc = tl.dot(q, tl.trans(k_tile)) * scale
            p = tl.exp(sc - lse_safe[:, None])
            p = tl.where(okh, p, 0.0)

            dp = tl.dot(do, tl.trans(v_tile))
            ds = (p * (dp - delta[:, None]) * scale).to(k_tile.dtype)

            dk += tl.dot(tl.trans(ds), q)
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)

    tl.store(DK + offs_k[:, None] * stride_kt + kv_head * stride_kh + offs_d[None, :], dk, mask=k_in[:, None])
    tl.store(DV + offs_k[:, None] * stride_vt + kv_head * stride_vh + offs_d[None, :], dv, mask=k_in[:, None])


def selection_to_block_bitmap(indices: Tensor, num_tokens: int, block_size: int) -> Tensor:
    """``[T, K]`` token indices (``-1`` pad) -> ``[T, ceil(T / block_size)]`` uint8 flags.

    A block is flagged when any of its tokens appears in the row. Tokens that the caller
    clamped away inside an otherwise selected block are re-excluded by the ``lo``/``hi``
    range test in the kernel, so this stays exact while being ``block_size``x smaller.
    """
    num_blocks = -(-num_tokens // block_size)
    flags = torch.zeros(indices.shape[0], num_blocks, dtype=torch.uint8, device=indices.device)
    valid = indices >= 0
    rows = torch.arange(indices.shape[0], device=indices.device).unsqueeze(1).expand_as(indices)
    blocks = torch.where(valid, indices // block_size, torch.zeros_like(indices))
    flags[rows[valid], blocks[valid].long()] = 1
    return flags


@triton.jit
def _set_compact_bits_kernel(IDS, ROWS, POSITION, START, BASE, SEL, WIDTH, WORDS, NB, RATIO: tl.constexpr,
                             TILE: tl.constexpr):
    source = tl.program_id(0).to(tl.int64)
    row = tl.load(ROWS + source).to(tl.int64)
    pos = tl.load(POSITION + row) - tl.load(START + row)
    base = tl.load(BASE + row)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    local_id = tl.load(IDS + source * WIDTH + cols, mask=cols < WIDTH, other=-1)
    partial = (cols == WIDTH) & ((pos + 1) % RATIO != 0)
    local_id = tl.where(partial, pos // RATIO, local_id)
    block = base + tl.maximum(local_id, 0)
    bits = tl.full((TILE, ), 1, tl.int32) << (block & 31)
    tl.atomic_or(SEL + row * WORDS + (block >> 5), bits, mask=(local_id >= 0) & (block < NB))


def compact_bitmap(ids, rows, positions, starts, bases, num_blocks, ratio):
    """Set document-relative selected blocks and the causal partial block directly in the bitmap."""
    words = (num_blocks + 31) // 32
    sel = torch.zeros(positions.shape[0], words, device=ids.device, dtype=torch.int32)
    width = ids.shape[1]
    _set_compact_bits_kernel[(len(rows), triton.cdiv(width + 1, 256))](
        ids.contiguous(),
        rows.contiguous(),
        positions,
        starts,
        bases,
        sel,
        width,
        words,
        num_blocks,
        RATIO=ratio,
        TILE=256)
    return sel


@triton.jit
def _set_sel_bits_kernel(
    INDICES,
    BLKBASE,
    TOKBASE,
    SEL,
    stride_it,
    stride_st,
    T,
    K,
    NB,
    BLK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k_blk = tl.program_id(1)
    offs_k = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (row < T) & (offs_k < K)
    idx = tl.load(INDICES + row * stride_it + offs_k, mask=mask, other=-1)
    valid = mask & (idx >= 0)
    bb = tl.load(BLKBASE + row, mask=row < T, other=0)
    tb = tl.load(TOKBASE + row, mask=row < T, other=0)
    b = bb + (idx - tb) // BLK
    b = tl.minimum(tl.maximum(b, 0), NB - 1)
    word = (b >> 5).to(tl.int64)
    bit = tl.full((BLOCK_K, ), 1, tl.int32) << (b & 31).to(tl.int32)
    tl.atomic_or(SEL + row * stride_st + word, bit, mask=valid)


@triton.jit
def _bitpacked_tile_mask_kernel(
    SEL,
    BLOCK_FIRST,
    BLOCK_LAST,
    TILE,
    stride_st,
    stride_tile,
    T,
    NW,
    NB,
    NKT,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    qt = tl.program_id(0).to(tl.int64)
    w_blk = tl.program_id(1).to(tl.int64)
    offs_w = w_blk * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = offs_w < NW
    r0 = qt * BQ
    acc = tl.zeros((BLOCK_W, ), dtype=tl.int32)
    for dr in range(0, BQ):
        r = r0 + dr
        val = tl.load(SEL + r * stride_st + offs_w, mask=(r < T) & w_mask, other=0)
        acc = acc | val
    if tl.sum((acc != 0).to(tl.int32), axis=0) != 0:
        base_b = offs_w * 32
        ones = tl.full((BLOCK_W, ), 1, dtype=tl.uint8)
        for bit_i in range(0, 32):
            b = base_b + bit_i
            active = (((acc >> bit_i) & 1) != 0) & w_mask & (b < NB)
            bf = tl.load(BLOCK_FIRST + b, mask=active, other=0) // BK
            bl = tl.load(BLOCK_LAST + b, mask=active, other=0) // BK
            tl.store(TILE + qt * stride_tile + bf, ones, mask=active & (bf < NKT))
            tl.store(TILE + qt * stride_tile + bl, ones, mask=active & (bl < NKT))


def build_bitpacked_sel(indices: Tensor, blk_base: Tensor, tok_base: Tensor, num_blocks: int,
                        block_size: int) -> Tensor:
    T, K = indices.shape
    nw = (num_blocks + 31) // 32
    sel = torch.zeros(T, nw, dtype=torch.int32, device=indices.device)
    if K == 0 or T == 0 or num_blocks == 0:
        return sel
    if indices.device.type == 'cpu':
        valid = indices >= 0
        if bool(valid.any()):
            rows = torch.arange(T, device=indices.device).unsqueeze(1).expand_as(indices)
            blk = (blk_base.unsqueeze(1).long() +
                   (indices - tok_base.unsqueeze(1)).div(block_size, rounding_mode='floor')).clamp_(0, num_blocks - 1)
            dense = torch.zeros(T, nw * 32, dtype=torch.int64, device=indices.device)
            dense[rows[valid], blk[valid]] = 1
            shifts = torch.arange(32, dtype=torch.int64, device=indices.device)
            sel = (dense.view(T, nw, 32) << shifts).sum(dim=-1).to(torch.int32)
        return sel
    idx_c = indices.contiguous()
    BLOCK_K = 256
    grid = (T, triton.cdiv(K, BLOCK_K))
    _set_sel_bits_kernel[grid](
        idx_c,
        blk_base.contiguous(),
        tok_base.contiguous(),
        sel,
        idx_c.stride(0),
        sel.stride(0),
        T,
        K,
        num_blocks,
        BLK=block_size,
        BLOCK_K=BLOCK_K,
    )
    return sel


def _tile_mask(sel: Tensor, block_first: Tensor, block_last: Tensor, bq: int, bk: int, key_length=None) -> Tensor:
    """``[NQT, NKT]`` bool: some query in query tile ``i`` selected a block with a token in key tile ``j``.

    Key tiles are absolute token ranges ``[j * bk, (j + 1) * bk)``, as the kernels walk them.
    ``block_first`` / ``block_last`` ``[NB]`` are each block's inclusive token span; packed
    block ids drift from ``token // block_size`` once a sequence length is off the grid.
    """
    T = sel.shape[0]
    nqt = -(-T // bq)
    nkt = -(-(T if key_length is None else key_length) // bk)
    if sel.dtype == torch.int32:
        nw = sel.shape[1]
        nb = block_first.shape[0]
        if sel.device.type == 'cpu':
            if nw == 0 or nb == 0:
                return torch.zeros(nqt, nkt, dtype=torch.bool, device=sel.device)
            shifts = torch.arange(32, dtype=torch.int64, device=sel.device)
            sel = ((sel.to(torch.int64).unsqueeze(-1) >> shifts) & 1).view(T, nw * 32)[:, :nb].to(torch.uint8)
        else:
            sel_c = sel.contiguous() if sel.stride(1) != 1 else sel
            tile = torch.zeros(nqt, nkt, dtype=torch.uint8, device=sel.device)
            if nw > 0 and nqt > 0:
                block_w = 128
                grid = (nqt, triton.cdiv(nw, block_w))
                _bitpacked_tile_mask_kernel[grid](
                    sel_c,
                    block_first.contiguous(),
                    block_last.contiguous(),
                    tile,
                    sel_c.stride(0),
                    tile.stride(0),
                    T,
                    nw,
                    nb,
                    nkt,
                    BQ=bq,
                    BK=bk,
                    BLOCK_W=block_w,
                )
            return tile > 0
    nb = sel.shape[1]
    if T == 0 or nb == 0:
        return torch.zeros(nqt, nkt, dtype=torch.bool, device=sel.device)
    full_q = (T // bq) * bq
    if full_q == T:
        picked = sel.view(nqt, bq, nb).amax(dim=1).to(torch.int32)
    elif full_q == 0:
        picked = sel.amax(dim=0, keepdim=True).to(torch.int32)
    else:
        picked = torch.cat(
            [
                sel[:full_q].view(T // bq, bq, nb).amax(dim=1),
                sel[full_q:].amax(dim=0, keepdim=True),
            ],
            dim=0,
        ).to(torch.int32)
    tile = torch.zeros(nqt, nkt, dtype=torch.int32, device=sel.device)
    # block_size <= bk, so a block touches at most the tiles of its first and last token
    tile.index_add_(1, block_first.long() // bk, picked)
    tile.index_add_(1, block_last.long() // bk, picked)
    return tile > 0


def _compact_tile_mask(mat: Tensor) -> tuple[Tensor, Tensor]:
    """``[R, C]`` bool -> (ascending column ids per row ``[R, maxc]`` int32, counts ``[R]`` int32)."""
    cnt = mat.sum(dim=1).to(torch.int32)
    maxc = max(int(cnt.max().item()), 1)
    order = torch.argsort((~mat).to(torch.int8), dim=1, stable=True)
    return order[:, :maxc].contiguous().to(torch.int32), cnt


def build_tile_index(sel: Tensor,
                     block_first: Tensor,
                     block_last: Tensor,
                     bq: int,
                     bk: int,
                     key_length=None) -> tuple[Tensor, Tensor]:
    """``[T, NB]`` block flags -> (``klist`` [NQT, maxc] int32, ``kcnt`` [NQT] int32).

    ``klist[i]`` lists, ascending, the key tiles that at least one query in query-tile
    ``i`` selected. Per-query exactness still comes from the in-kernel mask; this only
    decides which tiles are worth visiting.
    """
    return _compact_tile_mask(_tile_mask(sel, block_first, block_last, bq, bk, key_length))


def build_tile_index_pair(sel: Tensor, block_first: Tensor, block_last: Tensor, bq: int, bk: int, key_length=None):
    """Both directions of the tile map: (klist, kcnt) per query tile, (qlist, qcnt) per key tile.

    The transposed half is what lets dK/dV be keyed on the key tile and so avoid atomics.
    """
    tile = _tile_mask(sel, block_first, block_last, bq, bk, key_length)
    klist, kcnt = _compact_tile_mask(tile)
    qlist, qcnt = _compact_tile_mask(tile.t().contiguous())
    return klist, kcnt, qlist, qcnt


@dataclass
class QSARecomputeState:
    """One layer in one activation checkpoint, shared by its two forward passes."""
    blocks: Tensor
    saved: tuple[Tensor, Tensor] | None = None
    verify: bool = False


class _QSABlockSparseAttn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, sel, lo, hi, blk_base, tok_base, block_first, block_last, scale, block_size, recompute):
        T, Hq, D = q.shape
        Hkv = k.shape[1]
        assert Hq % Hkv == 0
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        selc = sel.contiguous()
        saved = recompute.saved if recompute is not None else None
        if saved is None or recompute.verify:
            o, lse = _QSABlockSparseAttn.compute_forward(qc, kc, vc, selc, lo, hi, blk_base, tok_base, block_first,
                                                         block_last, scale, block_size)
        if saved is not None:
            saved_o, saved_lse = saved
            if saved_o.shape != (T, Hq, D) or saved_lse.shape != (Hq, T):
                raise RuntimeError('Packed QSA checkpoint layout changed during recomputation')
            if recompute.verify and (not torch.equal(o, saved_o) or not torch.equal(lse, saved_lse)):
                raise RuntimeError('Packed QSA recomputation changed output or logsumexp')
            o, lse = saved
            recompute.saved = None
        elif recompute is not None:
            recompute.saved = o, lse
        ctx.save_for_backward(qc, kc, vc, selc, lo, hi, blk_base, tok_base, block_first, block_last, o, lse)
        ctx.scale = scale
        ctx.group = Hq // Hkv
        ctx.block_size = block_size
        return o.to(q.dtype)

    @staticmethod
    def compute_forward(qc, kc, vc, selc, lo, hi, blk_base, tok_base, block_first, block_last, scale, block_size):
        T, Hq, D = qc.shape
        S, Hkv, _ = kc.shape
        group = Hq // Hkv
        BQ, BK = 64, 64
        klist, kcnt = build_tile_index(selc, block_first, block_last, BQ, BK, S)
        o = torch.empty(T, Hq, D, device=qc.device, dtype=torch.float32)
        lse = torch.empty(Hq, T, device=qc.device, dtype=torch.float32)
        grid = (triton.cdiv(T, BQ), Hq)
        _qsa_bs_fwd_kernel[grid](
            qc,
            kc,
            vc,
            selc,
            lo,
            hi,
            blk_base,
            tok_base,
            klist,
            kcnt,
            o,
            lse,
            qc.stride(0),
            qc.stride(1),
            kc.stride(0),
            kc.stride(1),
            vc.stride(0),
            vc.stride(1),
            selc.stride(0),
            klist.stride(0),
            o.stride(0),
            o.stride(1),
            T,
            S,
            block_first.shape[0],
            scale,
            GROUP=group,
            D=D,
            BQ=BQ,
            BK=BK,
            BLK=block_size,
            BITPACKED=(selc.dtype == torch.int32),
            num_warps=8,
            num_stages=2,
        )
        return o, lse

    @staticmethod
    def backward(ctx, grad_out):
        qc, kc, vc, selc, lo, hi, blk_base, tok_base, block_first, block_last, o, lse = ctx.saved_tensors
        T, Hq, D = qc.shape
        do = grad_out.contiguous().to(qc.dtype)
        # delta once, in torch: both backward kernels need it and neither should redo it
        delta = (do.float() * o.float()).sum(-1).transpose(0, 1).contiguous()
        dq = torch.empty(T, Hq, D, device=qc.device, dtype=torch.float32)
        dk = torch.zeros(kc.shape, device=kc.device, dtype=torch.float32)
        dv = torch.zeros(vc.shape, device=vc.device, dtype=torch.float32)

        BQ, BK = 64, 32
        klist, kcnt, qlist, qcnt = build_tile_index_pair(selc, block_first, block_last, BQ, BK, kc.shape[0])
        common = (
            qc.stride(0),
            qc.stride(1),
            kc.stride(0),
            kc.stride(1),
            vc.stride(0),
            vc.stride(1),
            selc.stride(0),
        )
        _qsa_bs_dq_kernel[(triton.cdiv(T, BQ), Hq)](
            qc,
            kc,
            vc,
            selc,
            lo,
            hi,
            blk_base,
            tok_base,
            klist,
            kcnt,
            o,
            lse,
            do,
            dq,
            delta,
            *common,
            klist.stride(0),
            do.stride(0),
            do.stride(1),
            T,
            kc.shape[0],
            block_first.shape[0],
            ctx.scale,
            GROUP=ctx.group,
            D=D,
            BQ=BQ,
            BK=BK,
            BLK=ctx.block_size,
            BITPACKED=(selc.dtype == torch.int32),
            num_warps=8,
            num_stages=1,
        )
        _qsa_bs_dkdv_kernel[(triton.cdiv(kc.shape[0], BK), kc.shape[1])](
            qc,
            kc,
            vc,
            selc,
            lo,
            hi,
            blk_base,
            tok_base,
            qlist,
            qcnt,
            lse,
            do,
            delta,
            dk,
            dv,
            *common,
            qlist.stride(0),
            do.stride(0),
            do.stride(1),
            T,
            kc.shape[0],
            block_first.shape[0],
            ctx.scale,
            GROUP=ctx.group,
            D=D,
            BQ=BQ,
            BK=BK,
            BLK=ctx.block_size,
            BITPACKED=(selc.dtype == torch.int32),
            num_warps=8,
            num_stages=1,
        )
        return (dq.to(qc.dtype), dk.to(kc.dtype), dv.to(vc.dtype)) + (None, ) * 10


def qsa_block_sparse_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sel_blocks: Tensor,
    lo: Tensor,
    hi: Tensor,
    blk_base: Tensor,
    tok_base: Tensor,
    block_first: Tensor,
    block_last: Tensor,
    scale: float,
    block_size: int = 4,
    recompute: QSARecomputeState | None = None,
) -> Tensor:
    """``q`` [T, Hq, D], ``k``/``v`` [S, Hkv, D], ``sel_blocks`` [T, NB] uint8.

    ``lo``/``hi`` are the inclusive key range per query; ``blk_base``/``tok_base`` place
    the query's sequence in the packed block grid (both zero for a single sequence);
    ``block_first``/``block_last`` [NB] are each block's inclusive token span.
    """
    return _QSABlockSparseAttn.apply(q, k, v, sel_blocks, lo, hi, blk_base, tok_base, block_first, block_last, scale,
                                     block_size, recompute)


def qsa_sparse_attention_from_indices(q: Tensor,
                                      k: Tensor,
                                      v: Tensor,
                                      indices: Tensor,
                                      scale: float,
                                      block_size: int = 4) -> Tensor:
    """Drop-in for the gather kernel: derives the bitmap and range from ``indices``."""
    T = q.shape[0]
    sel = selection_to_block_bitmap(indices, T, block_size)
    valid = indices >= 0
    big = torch.iinfo(torch.int32).max
    lo = torch.where(valid, indices, torch.full_like(indices, big)).min(dim=1).values.to(torch.int32)
    hi = torch.where(valid, indices, torch.full_like(indices, -1)).max(dim=1).values.to(torch.int32)
    zeros = torch.zeros(T, dtype=torch.int32, device=q.device)
    block_first = torch.arange(sel.shape[1], dtype=torch.int32, device=q.device) * block_size
    block_last = (block_first + block_size).clamp_max(T) - 1
    return qsa_block_sparse_attention(q, k, v, sel, lo, hi, zeros, zeros, block_first, block_last, scale, block_size)


# ---------------------------------------------------------------------------
# Direct 4-token block-gather QSA sparse attention (GQA-packed FWD/dQ +
# Split-Q Block-CSR dK/dV). Preserves exact block/causal semantics and
# QSARecomputeState bit-exact verification while eliminating O(T * S/BK)
# dense tile scans and bitpacked selection bitmaps.
# ---------------------------------------------------------------------------


@triton.jit
def _qsa_build_compact_gblks_kernel(
    IDS,
    LO,
    HI,
    BLKBASE,
    GBLKS,
    stride_id,
    stride_g,
    T,
    K_BLK,
    NB,
    BLK: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    lo = tl.load(LO + row)
    hi = tl.load(HI + row)
    base = tl.load(BLKBASE + row)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    in_id = cols < K_BLK
    in_tail = cols == K_BLK
    lid = tl.load(IDS + row * stride_id + cols, mask=in_id, other=-1)
    pos = hi - lo
    has_tail = (pos >= 0) & (((pos + 1) % BLK) != 0)
    tail_lid = tl.where(has_tail, pos // BLK, -1)
    lid = tl.where(in_tail, tail_lid, lid)
    gblk = base + lid
    valid = (lid >= 0) & (gblk >= 0) & (gblk < NB)
    out = tl.where(valid, gblk, -1)
    tl.store(GBLKS + row * stride_g + cols, out, mask=cols <= K_BLK)


def build_compact_global_blocks(
    ids: Tensor,
    lo: Tensor,
    hi: Tensor,
    blk_base: Tensor,
    num_blocks: int,
    block_size: int,
) -> Tensor:
    """Convert local document-relative block IDs ``[T, K_blk]`` + causal partial tail
    into global block IDs ``[T, K_blk + 1]`` (``-1`` for masked slots).
    """
    T, k_blk = ids.shape
    g_blks = torch.empty((T, k_blk + 1), dtype=torch.int32, device=ids.device)
    if T == 0:
        return g_blks
    ids_c = ids.contiguous()
    TILE = 256
    _qsa_build_compact_gblks_kernel[(T, triton.cdiv(k_blk + 1, TILE))](
        ids_c,
        lo.contiguous(),
        hi.contiguous(),
        blk_base.contiguous(),
        g_blks,
        ids_c.stride(0),
        g_blks.stride(0),
        T,
        k_blk,
        num_blocks,
        BLK=block_size,
        TILE=TILE,
    )
    return g_blks


@triton.jit
def _qsa_direct_fwd_kernel(
    Q,
    K,
    V,
    GBLKS,
    LO,
    HI,
    BLOCK_FIRST,
    BLOCK_LAST,
    OUT,
    LSE,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_gt,
    stride_ot,
    stride_oh,
    T,
    W,
    scale,
    GROUP: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    BK_BLKS: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)
    offs_g = tl.arange(0, G_PAD)
    offs_d = tl.arange(0, D)
    g_mask = offs_g < GROUP
    h_idx = hkv * GROUP + offs_g

    q_reg = tl.load(
        Q + row * stride_qt + h_idx[:, None] * stride_qh + offs_d[None, :],
        mask=g_mask[:, None],
        other=0.0,
    )
    q_lo = tl.load(LO + row)
    q_hi = tl.load(HI + row)

    m_i = tl.full((G_PAD, ), float('-inf'), tl.float32)
    l_i = tl.zeros((G_PAD, ), tl.float32)
    acc = tl.zeros((G_PAD, D), tl.float32)

    LOG2E: tl.constexpr = 1.4426950408889634
    offs_b_local = tl.arange(0, BK_BLKS)
    offs_r = tl.arange(0, BLK)

    for slot0 in range(0, W, BK_BLKS):
        offs_slot = slot0 + offs_b_local
        b_ids = tl.load(GBLKS + row * stride_gt + offs_slot, mask=offs_slot < W, other=-1)
        if tl.max(b_ids, axis=0) >= 0:
            b_valid = b_ids >= 0
            safe_b = tl.where(b_valid, b_ids, 0).to(tl.int64)
            bf = tl.load(BLOCK_FIRST + safe_b, mask=b_valid, other=0)
            bl = tl.load(BLOCK_LAST + safe_b, mask=b_valid, other=-1)
            tok_2d = bf[:, None] + offs_r[None, :]
            ok_2d = b_valid[:, None] & (tok_2d <= bl[:, None]) & (tok_2d >= q_lo) & (tok_2d <= q_hi)
            tok = tl.reshape(tok_2d, (BK, ))
            ok = tl.reshape(ok_2d, (BK, ))
            if tl.sum(ok.to(tl.int32), axis=0) > 0:
                safe_tok = tl.where(ok, tok, 0).to(tl.int64)
                k_tile = tl.load(
                    K + safe_tok[:, None] * stride_kt + hkv * stride_kh + offs_d[None, :],
                    mask=ok[:, None],
                    other=0.0,
                )
                s = tl.dot(q_reg, tl.trans(k_tile)) * scale
                s = tl.where(ok[None, :], s, float('-inf'))

                m_ij = tl.max(s, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                m_use = tl.where(m_new == float('-inf'), 0.0, m_new)
                s_safe = tl.where(ok[None, :], s, m_use[:, None] - 1e9)
                p = tl.where(ok[None, :], tl.exp2((s_safe - m_use[:, None]) * LOG2E), 0.0)
                m_i_safe = tl.where(m_i == float('-inf'), m_use, m_i)
                alpha = tl.where(m_i == float('-inf'), 0.0, tl.exp2((m_i_safe - m_use) * LOG2E))

                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]

                v_tile = tl.load(
                    V + safe_tok[:, None] * stride_vt + hkv * stride_vh + offs_d[None, :],
                    mask=ok[:, None],
                    other=0.0,
                )
                acc += tl.dot(p.to(v_tile.dtype), v_tile)
                m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    out = acc / l_safe[:, None]
    tl.store(
        OUT + row * stride_ot + h_idx[:, None] * stride_oh + offs_d[None, :],
        out,
        mask=g_mask[:, None],
    )
    lse = tl.where(m_i == float('-inf'), float('-inf'), m_i + tl.log(l_safe))
    tl.store(LSE + h_idx * T + row, lse, mask=g_mask)


@triton.jit
def _qsa_direct_dq_kernel(
    Q,
    K,
    V,
    GBLKS,
    LO,
    HI,
    BLOCK_FIRST,
    BLOCK_LAST,
    LSE,
    DO,
    DELTA,
    DQ,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_gt,
    stride_dot,
    stride_doh,
    stride_dqt,
    stride_dqh,
    T,
    W,
    scale,
    GROUP: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    BK_BLKS: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)
    offs_g = tl.arange(0, G_PAD)
    offs_d = tl.arange(0, D)
    g_mask = offs_g < GROUP
    h_idx = hkv * GROUP + offs_g

    q_reg = tl.load(
        Q + row * stride_qt + h_idx[:, None] * stride_qh + offs_d[None, :],
        mask=g_mask[:, None],
        other=0.0,
    )
    do_reg = tl.load(
        DO + row * stride_dot + h_idx[:, None] * stride_doh + offs_d[None, :],
        mask=g_mask[:, None],
        other=0.0,
    )
    lse_reg = tl.load(LSE + h_idx * T + row, mask=g_mask, other=float('-inf'))
    delta_reg = tl.load(DELTA + h_idx * T + row, mask=g_mask, other=0.0)
    lse_valid = lse_reg != float('-inf')
    lse_safe = tl.where(lse_valid, lse_reg, 0.0)

    q_lo = tl.load(LO + row)
    q_hi = tl.load(HI + row)

    dq_acc = tl.zeros((G_PAD, D), tl.float32)

    LOG2E: tl.constexpr = 1.4426950408889634
    offs_b_local = tl.arange(0, BK_BLKS)
    offs_r = tl.arange(0, BLK)

    for slot0 in range(0, W, BK_BLKS):
        offs_slot = slot0 + offs_b_local
        b_ids = tl.load(GBLKS + row * stride_gt + offs_slot, mask=offs_slot < W, other=-1)
        if tl.max(b_ids, axis=0) >= 0:
            b_valid = b_ids >= 0
            safe_b = tl.where(b_valid, b_ids, 0).to(tl.int64)
            bf = tl.load(BLOCK_FIRST + safe_b, mask=b_valid, other=0)
            bl = tl.load(BLOCK_LAST + safe_b, mask=b_valid, other=-1)
            tok_2d = bf[:, None] + offs_r[None, :]
            ok_2d = b_valid[:, None] & (tok_2d <= bl[:, None]) & (tok_2d >= q_lo) & (tok_2d <= q_hi)
            tok = tl.reshape(tok_2d, (BK, ))
            ok = tl.reshape(ok_2d, (BK, ))
            if tl.sum(ok.to(tl.int32), axis=0) > 0:
                safe_tok = tl.where(ok, tok, 0).to(tl.int64)
                k_tile = tl.load(
                    K + safe_tok[:, None] * stride_kt + hkv * stride_kh + offs_d[None, :],
                    mask=ok[:, None],
                    other=0.0,
                )
                v_tile = tl.load(
                    V + safe_tok[:, None] * stride_vt + hkv * stride_vh + offs_d[None, :],
                    mask=ok[:, None],
                    other=0.0,
                )
                s = tl.dot(q_reg, tl.trans(k_tile)) * scale
                ok_g = ok[None, :] & lse_valid[:, None]
                s_safe = tl.where(ok_g, s, lse_safe[:, None] - 1e9)
                p = tl.where(ok_g, tl.exp2((s_safe - lse_safe[:, None]) * LOG2E), 0.0)
                dp = tl.dot(do_reg, tl.trans(v_tile))
                ds = p * (dp - delta_reg[:, None]) * scale
                dq_acc += tl.dot(ds.to(k_tile.dtype), k_tile)

    tl.store(
        DQ + row * stride_dqt + h_idx[:, None] * stride_dqh + offs_d[None, :],
        dq_acc,
        mask=g_mask[:, None],
    )


@triton.jit
def _qsa_csr_count_kernel(GBLKS, COUNTS, stride_gt, T, W, NB, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    b = tl.load(GBLKS + row * stride_gt + cols, mask=cols < W, other=-1)
    valid = (cols < W) & (b >= 0) & (b < NB)
    tl.atomic_add(COUNTS + tl.where(valid, b, 0), 1, mask=valid)


@triton.jit
def _qsa_csr_fill_kernel(GBLKS, CURSOR, CSR_Q, stride_gt, T, W, NB, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    b = tl.load(GBLKS + row * stride_gt + cols, mask=cols < W, other=-1)
    valid = (cols < W) & (b >= 0) & (b < NB)
    pos = tl.atomic_add(CURSOR + tl.where(valid, b, 0), 1, mask=valid)
    tl.store(CSR_Q + pos.to(tl.int64), row.to(tl.int32), mask=valid)


def _build_block_csr_tasks(g_blks: Tensor, num_blocks: int, max_q_per_cta: int = 2048):
    """Build 2-pass Triton Block-CSR (global block -> attending query rows) and Split-Q
    CTA schedule so hot attention-sink blocks parallelize across SMs instead of straggling.
    """
    T, W = g_blks.shape
    device = g_blks.device
    if T == 0 or W == 0 or num_blocks == 0:
        empty = torch.empty(0, dtype=torch.int32, device=device)
        return empty, empty, empty, empty, empty
    counts = torch.zeros(num_blocks, dtype=torch.int32, device=device)
    TILE = 256
    grid = (T, triton.cdiv(W, TILE))
    _qsa_csr_count_kernel[grid](g_blks, counts, g_blks.stride(0), T, W, num_blocks, TILE=TILE)

    offsets = torch.empty(num_blocks + 1, dtype=torch.int32, device=device)
    offsets[0] = 0
    torch.cumsum(counts, dim=0, out=offsets[1:])
    total_edges = int(offsets[-1].item())
    if total_edges == 0:
        empty = torch.empty(0, dtype=torch.int32, device=device)
        return empty, empty, empty, empty, empty

    csr_q = torch.empty(total_edges, dtype=torch.int32, device=device)
    cursor = offsets[:-1].clone()
    _qsa_csr_fill_kernel[grid](g_blks, cursor, csr_q, g_blks.stride(0), T, W, num_blocks, TILE=TILE)

    active_blks = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1).to(torch.int32)
    active_cnts = counts[active_blks]
    n_chunks = (active_cnts + max_q_per_cta - 1) // max_q_per_cta
    task_blk = torch.repeat_interleave(active_blks, n_chunks)
    task_split = torch.repeat_interleave((n_chunks > 1).to(torch.int32), n_chunks)
    chunk_starts = torch.cumsum(n_chunks, dim=0) - n_chunks
    local_chunk = torch.arange(task_blk.numel(), device=device, dtype=torch.int32) - torch.repeat_interleave(
        chunk_starts, n_chunks)
    blk_start = offsets[task_blk]
    blk_end = offsets[task_blk + 1]
    task_start = blk_start + local_chunk * max_q_per_cta
    task_end = torch.minimum(task_start + max_q_per_cta, blk_end)
    return csr_q, task_blk, task_start, task_end, task_split


@triton.jit
def _qsa_direct_dkdv_kernel(
    Q,
    K,
    V,
    LO,
    HI,
    BLOCK_FIRST,
    BLOCK_LAST,
    CSR_Q,
    TASK_BLK,
    TASK_START,
    TASK_END,
    TASK_SPLIT,
    LSE,
    DO,
    DELTA,
    DK,
    DV,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_dot,
    stride_doh,
    stride_dkt,
    stride_dkh,
    stride_dvt,
    stride_dvh,
    T,
    scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    BLK_PAD: tl.constexpr,
    BQ_Q: tl.constexpr,
    M: tl.constexpr,
):
    """GQA-flattened Block-CSR dK/dV kernel.

    Flattens (BQ_Q queries x GROUP heads sharing hkv) into a single M-row Tensor-Core
    MMA so all GROUP heads of each gathered query load as one contiguous burst with
    no inner head loop.
    """
    pid_task = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)
    T_i64 = tl.zeros((), tl.int64) + T

    b = tl.load(TASK_BLK + pid_task).to(tl.int64)
    e_start = tl.load(TASK_START + pid_task)
    e_end = tl.load(TASK_END + pid_task)
    is_split = tl.load(TASK_SPLIT + pid_task)

    bf = tl.load(BLOCK_FIRST + b)
    bl = tl.load(BLOCK_LAST + b)
    offs_r = tl.arange(0, BLK_PAD)
    offs_d = tl.arange(0, D)
    tok_ids = bf + offs_r
    tok_valid = (offs_r < BLK) & (tok_ids <= bl)
    safe_tok = tl.where(tok_valid, tok_ids, 0).to(tl.int64)

    k_b = tl.load(
        K + safe_tok[:, None] * stride_kt + hkv * stride_kh + offs_d[None, :],
        mask=tok_valid[:, None],
        other=0.0,
    )
    v_b = tl.load(
        V + safe_tok[:, None] * stride_vt + hkv * stride_vh + offs_d[None, :],
        mask=tok_valid[:, None],
        other=0.0,
    )

    dk_acc = tl.zeros((BLK_PAD, D), tl.float32)
    dv_acc = tl.zeros((BLK_PAD, D), tl.float32)

    LOG2E: tl.constexpr = 1.4426950408889634
    offs_m = tl.arange(0, M)
    q_local = offs_m // GROUP
    g_local = offs_m % GROUP
    m_in_group = q_local < BQ_Q
    h_local = hkv * GROUP + g_local

    for e0 in range(e_start, e_end, BQ_Q):
        offs_e = e0 + q_local
        e_valid = m_in_group & (offs_e < e_end)
        q_rows = tl.load(CSR_Q + offs_e.to(tl.int64), mask=e_valid, other=0).to(tl.int64)
        q_lo = tl.load(LO + q_rows, mask=e_valid, other=0)
        q_hi = tl.load(HI + q_rows, mask=e_valid, other=-1)

        q_flat = tl.load(
            Q + q_rows[:, None] * stride_qt + h_local[:, None] * stride_qh + offs_d[None, :],
            mask=e_valid[:, None],
            other=0.0,
        )
        do_flat = tl.load(
            DO + q_rows[:, None] * stride_dot + h_local[:, None] * stride_doh + offs_d[None, :],
            mask=e_valid[:, None],
            other=0.0,
        )
        lse_flat = tl.load(LSE + h_local * T_i64 + q_rows, mask=e_valid, other=float('-inf'))
        delta_flat = tl.load(DELTA + h_local * T_i64 + q_rows, mask=e_valid, other=0.0)
        lse_valid = lse_flat != float('-inf')
        lse_safe = tl.where(lse_valid, lse_flat, 0.0)

        ok = e_valid[:, None] & lse_valid[:, None] & tok_valid[None, :] & (tok_ids[None, :] >= q_lo[:, None]) & (
            tok_ids[None, :] <= q_hi[:, None])
        s = tl.dot(q_flat, tl.trans(k_b)) * scale
        s_safe = tl.where(ok, s, lse_safe[:, None] - 1e9)
        p = tl.where(ok, tl.exp2((s_safe - lse_safe[:, None]) * LOG2E), 0.0)

        dv_acc += tl.dot(tl.trans(p.to(do_flat.dtype)), do_flat)
        dp = tl.dot(do_flat, tl.trans(v_b))
        ds = p * (dp - delta_flat[:, None]) * scale
        dk_acc += tl.dot(tl.trans(ds.to(q_flat.dtype)), q_flat)

    dk_ptrs = DK + safe_tok[:, None] * stride_dkt + hkv * stride_dkh + offs_d[None, :]
    dv_ptrs = DV + safe_tok[:, None] * stride_dvt + hkv * stride_dvh + offs_d[None, :]
    if is_split == 0:
        tl.store(dk_ptrs, dk_acc, mask=tok_valid[:, None])
        tl.store(dv_ptrs, dv_acc, mask=tok_valid[:, None])
    else:
        tl.atomic_add(dk_ptrs, dk_acc, mask=tok_valid[:, None])
        tl.atomic_add(dv_ptrs, dv_acc, mask=tok_valid[:, None])


# ---------------------------------------------------------------------------
# QSA Core v2:
#   1) 2-Query Super-Tile (BQ=2, M=16 for GROUP=8) sorted pair-merge FWD & dQ
#      -> 100% Tensor-Core utilization, ~1.6-2.4x faster FWD/dQ, bf16 direct out.
#   2) 32-Token Super-Block (SUPER=8 for BLK=4) packed CSR dK/dV
#      -> 100% Tensor-Core utilization (0% BLK_PAD waste), ~2.5x faster dK/dV.
#   All dynamic-T kernels use do_not_specialize for zero recompilation.
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=['T', 'W', 'NB'])
def _qsa_pair_sort_keys_kernel(
    GBLKS,
    RAW_KEYS,
    stride_gt,
    T,
    W,
    NB,
    W_MAIN: tl.constexpr,
):
    pair = tl.program_id(0).to(tl.int64)
    r0 = pair * 2
    r1 = r0 + 1
    if r0 >= T:
        return
    SENT: tl.constexpr = 0x7FFFFFFF
    offs = tl.arange(0, W_MAIN)
    in_w = offs < W
    b0 = tl.load(GBLKS + r0 * stride_gt + offs, mask=in_w, other=-1)
    v0 = in_w & (b0 >= 0) & (b0 < NB)
    k0 = tl.where(v0, b0 << 1, SENT)

    r1_ok = r1 < T
    b1 = tl.load(GBLKS + r1 * stride_gt + offs, mask=r1_ok & in_w, other=-1)
    v1 = r1_ok & in_w & (b1 >= 0) & (b1 < NB)
    k1 = tl.where(v1, (b1 << 1) | 1, SENT)

    both = tl.reshape(tl.join(k0, k1), (W_MAIN * 2, ))
    s = tl.sort(both)
    tl.store(RAW_KEYS + pair * (W_MAIN * 2) + tl.arange(0, W_MAIN * 2), s)


@triton.jit(do_not_specialize=['T', 'W', 'NB', 'N_PAIRS', 'U_MAX'])
def _qsa_pair_compact_kernel(
    RAW_KEYS,
    GBLKS,
    PAIR_PACKED,
    PAIR_LEN,
    stride_gt,
    T,
    W,
    NB,
    N_PAIRS,
    U_MAX,
    W_MAIN: tl.constexpr,
    U_SORT: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    pair = tl.program_id(0).to(tl.int64)
    if pair >= N_PAIRS:
        return
    SENT: tl.constexpr = 0x7FFFFFFF
    offs = tl.arange(0, U_SORT)
    raw_base = pair * U_SORT
    cur = tl.load(RAW_KEYS + raw_base + offs)
    valid = cur != SENT
    blk = cur >> 1
    qbit = cur & 1

    prev = tl.load(RAW_KEYS + raw_base + offs - 1, mask=offs > 0, other=SENT)
    is_head = valid & ((offs == 0) | (prev == SENT) | ((prev >> 1) != blk))
    nxt = tl.load(RAW_KEYS + raw_base + offs + 1, mask=(offs + 1) < U_SORT, other=SENT)
    same_nxt = is_head & (nxt != SENT) & ((nxt >> 1) == blk) & ((nxt & 1) != qbit)
    mask2 = tl.where(same_nxt, 3, 1 << qbit)

    r0 = pair * 2
    r1 = r0 + 1
    t0_valid = False
    t1_valid = False
    t0 = 0
    t1 = 0
    t0_merged = False
    t1_merged = False
    if HAS_TAIL:
        t0 = tl.load(GBLKS + r0 * stride_gt + W_MAIN)
        t0_valid = (t0 >= 0) & (t0 < NB)
        m_t0 = is_head & t0_valid & (blk == t0)
        mask2 = tl.where(m_t0, mask2 | 1, mask2)
        t0_merged = tl.sum(m_t0.to(tl.int32), axis=0) > 0

        r1_ok = r1 < T
        t1 = tl.load(GBLKS + r1 * stride_gt + W_MAIN, mask=r1_ok, other=-1)
        t1_valid = r1_ok & (t1 >= 0) & (t1 < NB)
        m_t1 = is_head & t1_valid & (blk == t1)
        mask2 = tl.where(m_t1, mask2 | 2, mask2)
        t1_merged = tl.sum(m_t1.to(tl.int32), axis=0) > 0

    dst = tl.cumsum(is_head.to(tl.int32), axis=0) - 1
    total = tl.sum(is_head.to(tl.int32), axis=0)
    out_base = pair * U_MAX
    packed = (blk << 2) | mask2
    tl.store(PAIR_PACKED + out_base + dst, packed, mask=is_head)

    if HAS_TAIL:
        emit0 = t0_valid & (~t0_merged)
        emit1 = t1_valid & (~t1_merged)
        if emit0 & emit1 & (t0 == t1):
            tl.store(PAIR_PACKED + out_base + total, (t0 << 2) | 3)
            total += 1
        else:
            if emit0:
                tl.store(PAIR_PACKED + out_base + total, (t0 << 2) | 1)
                total += 1
            if emit1:
                tl.store(PAIR_PACKED + out_base + total, (t1 << 2) | 2)
                total += 1

    tl.store(PAIR_LEN + pair, total)


def _build_pair_packed_blocks(g_blks: Tensor, num_blocks: int) -> tuple[Tensor, Tensor, int]:
    T, W = g_blks.shape
    device = g_blks.device
    n_pairs = (T + 1) // 2
    has_tail = W == 513
    w_main = 512 if has_tail else triton.next_power_of_2(max(1, W))
    u_sort = w_main * 2
    u_max = u_sort + (2 if has_tail else 0)
    raw_keys = torch.empty((n_pairs, u_sort), dtype=torch.int32, device=device)
    pair_packed = torch.empty((n_pairs, u_max), dtype=torch.int32, device=device)
    pair_len = torch.empty((n_pairs, ), dtype=torch.int32, device=device)
    _qsa_pair_sort_keys_kernel[(n_pairs, )](
        g_blks,
        raw_keys,
        g_blks.stride(0),
        T,
        W,
        num_blocks,
        W_MAIN=w_main,
        num_warps=4,
    )
    _qsa_pair_compact_kernel[(n_pairs, )](
        raw_keys,
        g_blks,
        pair_packed,
        pair_len,
        g_blks.stride(0),
        T,
        W,
        num_blocks,
        n_pairs,
        u_max,
        W_MAIN=w_main,
        U_SORT=u_sort,
        HAS_TAIL=has_tail,
        num_warps=4,
    )
    del raw_keys
    return pair_packed, pair_len, u_max


@triton.jit(do_not_specialize=['T', 'U_MAX'])
def _qsa_pair_fwd_v2_kernel(
    Q,
    K,
    V,
    PAIR_PACKED,
    PAIR_LEN,
    LO,
    HI,
    BLOCK_FIRST,
    BLOCK_LAST,
    OUT,
    LSE,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_ot,
    stride_oh,
    T,
    U_MAX,
    scale,
    GROUP: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    BK_BLKS: tl.constexpr,
    BK: tl.constexpr,
):
    pair = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)
    r0 = pair * 2
    offs_m = tl.arange(0, M)
    q_idx = offs_m // GROUP
    g_idx = offs_m % GROUP
    rows_m = r0 + q_idx
    m_valid = (offs_m < (2 * GROUP)) & (rows_m < T)
    h_idx = hkv * GROUP + g_idx
    offs_d = tl.arange(0, D)

    q_reg = tl.load(
        Q + rows_m[:, None] * stride_qt + h_idx[:, None] * stride_qh + offs_d[None, :],
        mask=m_valid[:, None],
        other=0.0,
    )
    q_lo = tl.load(LO + rows_m, mask=m_valid, other=0)
    q_hi = tl.load(HI + rows_m, mask=m_valid, other=-1)
    q_bit = 1 << q_idx

    m_i = tl.full((M, ), float('-inf'), tl.float32)
    l_i = tl.zeros((M, ), tl.float32)
    acc = tl.zeros((M, D), tl.float32)

    n_blks = tl.load(PAIR_LEN + pair)
    LOG2E: tl.constexpr = 1.4426950408889634
    offs_b = tl.arange(0, BK_BLKS)
    offs_r = tl.arange(0, BLK)
    base = pair * U_MAX

    for slot0 in range(0, n_blks, BK_BLKS):
        offs_s = slot0 + offs_b
        s_in = offs_s < n_blks
        p_val = tl.load(PAIR_PACKED + base + offs_s, mask=s_in, other=0)
        b_ids = (p_val >> 2).to(tl.int64)
        b_m2 = p_val & 3
        bf = tl.load(BLOCK_FIRST + b_ids, mask=s_in, other=0)
        bl = tl.load(BLOCK_LAST + b_ids, mask=s_in, other=-1)
        tok_2d = bf[:, None] + offs_r[None, :]
        tok_v_2d = s_in[:, None] & (tok_2d <= bl[:, None])
        m2_2d = tl.broadcast_to(b_m2[:, None], (BK_BLKS, BLK))
        tok = tl.reshape(tok_2d, (BK, ))
        tok_v = tl.reshape(tok_v_2d, (BK, ))
        m2 = tl.reshape(m2_2d, (BK, ))

        safe_tok = tl.where(tok_v, tok, 0).to(tl.int64)
        k_tile = tl.load(
            K + safe_tok[:, None] * stride_kt + hkv * stride_kh + offs_d[None, :],
            mask=tok_v[:, None],
            other=0.0,
        )
        s = tl.dot(q_reg, tl.trans(k_tile)) * scale
        ok = (
            m_valid[:, None]
            & tok_v[None, :]
            & ((m2[None, :] & q_bit[:, None]) != 0)
            & (tok[None, :] >= q_lo[:, None])
            & (tok[None, :] <= q_hi[:, None])
        )
        s = tl.where(ok, s, float('-inf'))

        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        m_use = tl.where(m_new == float('-inf'), 0.0, m_new)
        s_safe = tl.where(ok, s, m_use[:, None] - 1e9)
        p = tl.where(ok, tl.exp2((s_safe - m_use[:, None]) * LOG2E), 0.0)
        m_i_safe = tl.where(m_i == float('-inf'), m_use, m_i)
        alpha = tl.where(m_i == float('-inf'), 0.0, tl.exp2((m_i_safe - m_use) * LOG2E))

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_tile = tl.load(
            V + safe_tok[:, None] * stride_vt + hkv * stride_vh + offs_d[None, :],
            mask=tok_v[:, None],
            other=0.0,
        )
        acc += tl.dot(p.to(v_tile.dtype), v_tile)
        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    out = (acc / l_safe[:, None]).to(OUT.dtype.element_ty)
    tl.store(
        OUT + rows_m[:, None] * stride_ot + h_idx[:, None] * stride_oh + offs_d[None, :],
        out,
        mask=m_valid[:, None],
    )
    lse = tl.where(m_i == float('-inf'), float('-inf'), m_i + tl.log(l_safe))
    tl.store(LSE + h_idx * T + rows_m, lse, mask=m_valid)


@triton.jit(do_not_specialize=['T', 'U_MAX'])
def _qsa_pair_dq_v2_kernel(
    Q,
    K,
    V,
    PAIR_PACKED,
    PAIR_LEN,
    LO,
    HI,
    BLOCK_FIRST,
    BLOCK_LAST,
    LSE,
    DO,
    DELTA,
    DQ,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_dot,
    stride_doh,
    stride_dqt,
    stride_dqh,
    T,
    U_MAX,
    scale,
    GROUP: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    BK_BLKS: tl.constexpr,
    BK: tl.constexpr,
):
    pair = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)
    r0 = pair * 2
    offs_m = tl.arange(0, M)
    q_idx = offs_m // GROUP
    g_idx = offs_m % GROUP
    rows_m = r0 + q_idx
    m_valid = (offs_m < (2 * GROUP)) & (rows_m < T)
    h_idx = hkv * GROUP + g_idx
    offs_d = tl.arange(0, D)

    q_reg = tl.load(
        Q + rows_m[:, None] * stride_qt + h_idx[:, None] * stride_qh + offs_d[None, :],
        mask=m_valid[:, None],
        other=0.0,
    )
    do_reg = tl.load(
        DO + rows_m[:, None] * stride_dot + h_idx[:, None] * stride_doh + offs_d[None, :],
        mask=m_valid[:, None],
        other=0.0,
    )
    lse_reg = tl.load(LSE + h_idx * T + rows_m, mask=m_valid, other=float('-inf'))
    delta_reg = tl.load(DELTA + h_idx * T + rows_m, mask=m_valid, other=0.0)
    lse_valid = lse_reg != float('-inf')
    lse_safe = tl.where(lse_valid, lse_reg, 0.0)
    q_lo = tl.load(LO + rows_m, mask=m_valid, other=0)
    q_hi = tl.load(HI + rows_m, mask=m_valid, other=-1)
    q_bit = 1 << q_idx

    dq_acc = tl.zeros((M, D), tl.float32)
    n_blks = tl.load(PAIR_LEN + pair)
    LOG2E: tl.constexpr = 1.4426950408889634
    offs_b = tl.arange(0, BK_BLKS)
    offs_r = tl.arange(0, BLK)
    base = pair * U_MAX

    for slot0 in range(0, n_blks, BK_BLKS):
        offs_s = slot0 + offs_b
        s_in = offs_s < n_blks
        p_val = tl.load(PAIR_PACKED + base + offs_s, mask=s_in, other=0)
        b_ids = (p_val >> 2).to(tl.int64)
        b_m2 = p_val & 3
        bf = tl.load(BLOCK_FIRST + b_ids, mask=s_in, other=0)
        bl = tl.load(BLOCK_LAST + b_ids, mask=s_in, other=-1)
        tok_2d = bf[:, None] + offs_r[None, :]
        tok_v_2d = s_in[:, None] & (tok_2d <= bl[:, None])
        m2_2d = tl.broadcast_to(b_m2[:, None], (BK_BLKS, BLK))
        tok = tl.reshape(tok_2d, (BK, ))
        tok_v = tl.reshape(tok_v_2d, (BK, ))
        m2 = tl.reshape(m2_2d, (BK, ))

        safe_tok = tl.where(tok_v, tok, 0).to(tl.int64)
        k_tile = tl.load(
            K + safe_tok[:, None] * stride_kt + hkv * stride_kh + offs_d[None, :],
            mask=tok_v[:, None],
            other=0.0,
        )
        v_tile = tl.load(
            V + safe_tok[:, None] * stride_vt + hkv * stride_vh + offs_d[None, :],
            mask=tok_v[:, None],
            other=0.0,
        )
        s = tl.dot(q_reg, tl.trans(k_tile)) * scale
        ok = (
            m_valid[:, None]
            & lse_valid[:, None]
            & tok_v[None, :]
            & ((m2[None, :] & q_bit[:, None]) != 0)
            & (tok[None, :] >= q_lo[:, None])
            & (tok[None, :] <= q_hi[:, None])
        )
        s_safe = tl.where(ok, s, lse_safe[:, None] - 1e9)
        p = tl.where(ok, tl.exp2((s_safe - lse_safe[:, None]) * LOG2E), 0.0)
        dp = tl.dot(do_reg, tl.trans(v_tile))
        ds = p * (dp - delta_reg[:, None]) * scale
        dq_acc += tl.dot(ds.to(k_tile.dtype), k_tile)

    tl.store(
        DQ + rows_m[:, None] * stride_dqt + h_idx[:, None] * stride_dqh + offs_d[None, :],
        dq_acc.to(DQ.dtype.element_ty),
        mask=m_valid[:, None],
    )


@triton.jit(do_not_specialize=['T', 'W', 'NB'])
def _qsa_sort_main_rows_kernel(
    GBLKS,
    SORTED_G,
    stride_gt,
    T,
    W,
    NB,
    W_MAIN: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    SENT: tl.constexpr = 0x7FFFFFFF
    offs = tl.arange(0, W_MAIN)
    in_w = offs < W
    b = tl.load(GBLKS + row * stride_gt + offs, mask=in_w, other=-1)
    valid = in_w & (b >= 0) & (b < NB)
    b_sorted = tl.sort(tl.where(valid, b, SENT))
    tl.store(SORTED_G + row * W + offs, tl.where(b_sorted != SENT, b_sorted, -1), mask=in_w)
    if HAS_TAIL:
        tb = tl.load(GBLKS + row * stride_gt + W_MAIN)
        tv = (tb >= 0) & (tb < NB)
        tl.store(SORTED_G + row * W + W_MAIN, tl.where(tv, tb, -1))


@triton.jit(do_not_specialize=['T', 'W'])
def _qsa_super_dedup_count_v2_kernel(
    SORTED_G,
    SB_IDS,
    SB_MASKS,
    SB_COUNTS,
    T,
    W,
    SB_SHIFT: tl.constexpr,
    SUPER: tl.constexpr,
    W_MAIN: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    base = row * W
    offs = tl.arange(0, W_MAIN)
    in_w = offs < W
    cur = tl.load(SORTED_G + base + offs, mask=in_w, other=-1)
    valid = in_w & (cur >= 0)
    sb = cur >> SB_SHIFT
    sub = cur & (SUPER - 1)

    prev1 = tl.load(SORTED_G + base + offs - 1, mask=offs > 0, other=-1)
    is_head = valid & ((offs == 0) | (prev1 < 0) | ((prev1 >> SB_SHIFT) != sb))

    m = tl.where(valid, 1 << sub, 0)
    for k in tl.static_range(1, SUPER):
        nk = tl.load(SORTED_G + base + offs + k, mask=(offs + k) < W_MAIN, other=-1)
        samek = is_head & (nk >= 0) & ((nk >> SB_SHIFT) == sb)
        m = tl.where(samek, m | (1 << (nk & (SUPER - 1))), m)

    if HAS_TAIL:
        tail_b = tl.load(SORTED_G + base + W_MAIN)
        tail_valid = tail_b >= 0
        tail_sb = tail_b >> SB_SHIFT
        tail_sub = tail_b & (SUPER - 1)
        match_tail = is_head & tail_valid & (sb == tail_sb)
        m = tl.where(match_tail, m | (1 << tail_sub), m)
        tail_merged = tl.sum(match_tail.to(tl.int32), axis=0) > 0

    tl.store(SB_IDS + base + offs, tl.where(is_head, sb, -1), mask=in_w)
    tl.store(SB_MASKS + base + offs, tl.where(is_head, m, 0).to(tl.uint8), mask=in_w)
    tl.atomic_add(SB_COUNTS + tl.where(is_head, sb, 0), 1, mask=is_head)

    if HAS_TAIL:
        emit_tail = tail_valid & (~tail_merged)
        tl.store(SB_IDS + base + W_MAIN, tl.where(emit_tail, tail_sb, -1))
        tl.store(SB_MASKS + base + W_MAIN, tl.where(emit_tail, 1 << tail_sub, 0).to(tl.uint8))
        if emit_tail:
            tl.atomic_add(SB_COUNTS + tail_sb, 1)


@triton.jit(do_not_specialize=['T', 'W'])
def _qsa_super_csr_fill_v2_kernel(
    SB_IDS,
    SB_MASKS,
    CURSOR,
    CSR_EDGES,
    T,
    W,
    SUPER: tl.constexpr,
    W_MAIN: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    base = row * W
    offs = tl.arange(0, W_MAIN)
    in_w = offs < W
    sb = tl.load(SB_IDS + base + offs, mask=in_w, other=-1)
    valid = in_w & (sb >= 0)
    mask = tl.load(SB_MASKS + base + offs, mask=valid, other=0).to(tl.int32)
    pos = tl.atomic_add(CURSOR + tl.where(valid, sb, 0), 1, mask=valid)
    packed = (row.to(tl.int32) << SUPER) | mask
    tl.store(CSR_EDGES + pos.to(tl.int64), packed, mask=valid)
    if HAS_TAIL:
        sb_t = tl.load(SB_IDS + base + W_MAIN)
        if sb_t >= 0:
            m_t = tl.load(SB_MASKS + base + W_MAIN).to(tl.int32)
            p_t = tl.atomic_add(CURSOR + sb_t, 1)
            tl.store(CSR_EDGES + p_t.to(tl.int64), (row.to(tl.int32) << SUPER) | m_t)


def _build_super_block_csr_tasks(
    g_blks: Tensor,
    num_blocks: int,
    super_blks: int,
    max_q_per_cta: int = 2048,
):
    T, W = g_blks.shape
    device = g_blks.device
    if T == 0 or W == 0 or num_blocks == 0:
        empty = torch.empty(0, dtype=torch.int32, device=device)
        return empty, empty, empty, empty, empty
    nsb = (num_blocks + super_blks - 1) // super_blks
    sb_shift = int(super_blks).bit_length() - 1
    has_tail = W == 513
    w_main = 512 if has_tail else triton.next_power_of_2(max(1, W))

    sorted_g = torch.empty((T, W), dtype=torch.int32, device=device)
    sb_ids = torch.empty((T, W), dtype=torch.int32, device=device)
    sb_masks = torch.empty((T, W), dtype=torch.uint8, device=device)
    sb_counts = torch.zeros(nsb, dtype=torch.int32, device=device)

    _qsa_sort_main_rows_kernel[(T, )](
        g_blks,
        sorted_g,
        g_blks.stride(0),
        T,
        W,
        num_blocks,
        W_MAIN=w_main,
        HAS_TAIL=has_tail,
        num_warps=4,
    )
    _qsa_super_dedup_count_v2_kernel[(T, )](
        sorted_g,
        sb_ids,
        sb_masks,
        sb_counts,
        T,
        W,
        SB_SHIFT=sb_shift,
        SUPER=super_blks,
        W_MAIN=w_main,
        HAS_TAIL=has_tail,
        num_warps=4,
    )
    del sorted_g

    offsets = torch.empty(nsb + 1, dtype=torch.int32, device=device)
    offsets[0] = 0
    torch.cumsum(sb_counts, dim=0, out=offsets[1:])
    total_edges = int(offsets[-1].item())
    if total_edges == 0:
        empty = torch.empty(0, dtype=torch.int32, device=device)
        return empty, empty, empty, empty, empty

    csr_edges = torch.empty(total_edges, dtype=torch.int32, device=device)
    cursor = offsets[:-1].clone()
    _qsa_super_csr_fill_v2_kernel[(T, )](
        sb_ids,
        sb_masks,
        cursor,
        csr_edges,
        T,
        W,
        SUPER=super_blks,
        W_MAIN=w_main,
        HAS_TAIL=has_tail,
        num_warps=4,
    )
    del sb_ids, sb_masks, cursor

    active_sbs = torch.nonzero(sb_counts > 0, as_tuple=False).squeeze(-1).to(torch.int32)
    active_cnts = sb_counts[active_sbs]
    n_chunks = (active_cnts + max_q_per_cta - 1) // max_q_per_cta
    task_sb = torch.repeat_interleave(active_sbs, n_chunks)
    task_split = torch.repeat_interleave((n_chunks > 1).to(torch.int32), n_chunks)
    chunk_starts = torch.cumsum(n_chunks, dim=0) - n_chunks
    local_chunk = torch.arange(task_sb.numel(), device=device, dtype=torch.int32) - torch.repeat_interleave(
        chunk_starts, n_chunks)
    sb_start = offsets[task_sb]
    sb_end = offsets[task_sb + 1]
    task_start = sb_start + local_chunk * max_q_per_cta
    task_end = torch.minimum(task_start + max_q_per_cta, sb_end)
    return csr_edges, task_sb, task_start, task_end, task_split


@triton.jit(do_not_specialize=['T', 'NB'])
def _qsa_super_dkdv_v2_kernel(
    Q,
    K,
    V,
    LO,
    HI,
    BLOCK_FIRST,
    BLOCK_LAST,
    CSR_EDGES,
    TASK_SB,
    TASK_START,
    TASK_END,
    TASK_SPLIT,
    LSE,
    DO,
    DELTA,
    DK,
    DV,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_dot,
    stride_doh,
    stride_dkt,
    stride_dkh,
    stride_dvt,
    stride_dvh,
    T,
    NB,
    scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    SUPER: tl.constexpr,
    SB_TOK: tl.constexpr,
    BQ_Q: tl.constexpr,
    M: tl.constexpr,
):
    pid_task = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)
    T_i64 = tl.zeros((), tl.int64) + T

    sb = tl.load(TASK_SB + pid_task).to(tl.int64)
    e_start = tl.load(TASK_START + pid_task)
    e_end = tl.load(TASK_END + pid_task)
    is_split = tl.load(TASK_SPLIT + pid_task)

    offs_r = tl.arange(0, SB_TOK)
    sub_idx = offs_r // BLK
    sub_off = offs_r % BLK
    b_ids = sb * SUPER + sub_idx
    b_in = b_ids < NB
    safe_b = tl.where(b_in, b_ids, 0)
    bf = tl.load(BLOCK_FIRST + safe_b, mask=b_in, other=0)
    bl = tl.load(BLOCK_LAST + safe_b, mask=b_in, other=-1)
    tok_ids = bf + sub_off
    tok_valid = b_in & (tok_ids <= bl)
    safe_tok = tl.where(tok_valid, tok_ids, 0).to(tl.int64)

    offs_d = tl.arange(0, D)
    k_b = tl.load(
        K + safe_tok[:, None] * stride_kt + hkv * stride_kh + offs_d[None, :],
        mask=tok_valid[:, None],
        other=0.0,
    )
    v_b = tl.load(
        V + safe_tok[:, None] * stride_vt + hkv * stride_vh + offs_d[None, :],
        mask=tok_valid[:, None],
        other=0.0,
    )

    dk_acc = tl.zeros((SB_TOK, D), tl.float32)
    dv_acc = tl.zeros((SB_TOK, D), tl.float32)

    LOG2E: tl.constexpr = 1.4426950408889634
    MASK_BITS: tl.constexpr = (1 << SUPER) - 1
    offs_m = tl.arange(0, M)
    q_local = offs_m // GROUP
    g_local = offs_m % GROUP
    m_in_group = q_local < BQ_Q
    h_local = hkv * GROUP + g_local

    for e0 in range(e_start, e_end, BQ_Q):
        offs_e = e0 + q_local
        e_valid = m_in_group & (offs_e < e_end)
        packed = tl.load(CSR_EDGES + offs_e.to(tl.int64), mask=e_valid, other=0)
        q_rows = (packed >> SUPER).to(tl.int64)
        q_mask = packed & MASK_BITS

        q_lo = tl.load(LO + q_rows, mask=e_valid, other=0)
        q_hi = tl.load(HI + q_rows, mask=e_valid, other=-1)

        q_flat = tl.load(
            Q + q_rows[:, None] * stride_qt + h_local[:, None] * stride_qh + offs_d[None, :],
            mask=e_valid[:, None],
            other=0.0,
        )
        do_flat = tl.load(
            DO + q_rows[:, None] * stride_dot + h_local[:, None] * stride_doh + offs_d[None, :],
            mask=e_valid[:, None],
            other=0.0,
        )
        lse_flat = tl.load(LSE + h_local * T_i64 + q_rows, mask=e_valid, other=float('-inf'))
        delta_flat = tl.load(DELTA + h_local * T_i64 + q_rows, mask=e_valid, other=0.0)
        lse_valid = lse_flat != float('-inf')
        lse_safe = tl.where(lse_valid, lse_flat, 0.0)

        sub_ok = ((q_mask[:, None] >> sub_idx[None, :]) & 1) != 0
        ok = (
            e_valid[:, None]
            & lse_valid[:, None]
            & tok_valid[None, :]
            & sub_ok
            & (tok_ids[None, :] >= q_lo[:, None])
            & (tok_ids[None, :] <= q_hi[:, None])
        )

        s = tl.dot(q_flat, tl.trans(k_b)) * scale
        s_safe = tl.where(ok, s, lse_safe[:, None] - 1e9)
        p = tl.where(ok, tl.exp2((s_safe - lse_safe[:, None]) * LOG2E), 0.0)

        dv_acc += tl.dot(tl.trans(p.to(do_flat.dtype)), do_flat)
        dp = tl.dot(do_flat, tl.trans(v_b))
        ds = p * (dp - delta_flat[:, None]) * scale
        dk_acc += tl.dot(tl.trans(ds.to(q_flat.dtype)), q_flat)

    dk_ptrs = DK + safe_tok[:, None] * stride_dkt + hkv * stride_dkh + offs_d[None, :]
    dv_ptrs = DV + safe_tok[:, None] * stride_dvt + hkv * stride_dvh + offs_d[None, :]
    if is_split == 0:
        tl.store(dk_ptrs, dk_acc, mask=tok_valid[:, None])
        tl.store(dv_ptrs, dv_acc, mask=tok_valid[:, None])
    else:
        tl.atomic_add(dk_ptrs, dk_acc, mask=tok_valid[:, None])
        tl.atomic_add(dv_ptrs, dv_acc, mask=tok_valid[:, None])


def _can_use_pair_v2(T: int, W: int, group: int, block_size: int, num_blocks: int) -> bool:
    return (
        use_qsa_core_v2()
        and T >= 2
        and 1 <= W <= 513
        and group <= 8
        and block_size <= 16
        and num_blocks < (1 << 29)
    )


def _can_use_super_dkdv_v2(T: int, W: int, block_size: int) -> bool:
    return (
        use_qsa_core_v2()
        and T > 0
        and 1 <= W <= 513
        and block_size in (1, 2, 4, 8)
        and T < (1 << 23)
    )


class _QSADirectBlockAttn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, g_blks, lo, hi, block_first, block_last, scale, block_size, recompute):
        T, Hq, D = q.shape
        Hkv = k.shape[1]
        assert Hq % Hkv == 0
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        g_blksc = g_blks.contiguous()
        loc, hic = lo.contiguous(), hi.contiguous()
        bf_c, bl_c = block_first.contiguous(), block_last.contiguous()

        pair_packed = None
        pair_len = None
        u_max = 0
        saved = recompute.saved if recompute is not None else None
        if saved is None or recompute.verify:
            o, lse, pair_packed, pair_len, u_max = _QSADirectBlockAttn.compute_forward_v2(
                qc, kc, vc, g_blksc, loc, hic, bf_c, bl_c, scale, block_size
            )
        if saved is not None:
            saved_o, saved_lse = saved
            if saved_o.shape != (T, Hq, D) or saved_lse.shape != (Hq, T):
                raise RuntimeError('Packed QSA checkpoint layout changed during recomputation')
            if recompute.verify and (not torch.equal(o, saved_o) or not torch.equal(lse, saved_lse)):
                raise RuntimeError('Packed QSA recomputation changed output or logsumexp')
            o, lse = saved
            recompute.saved = None
        elif recompute is not None:
            recompute.saved = o, lse

        # Only cache pair buffers across fwd->bwd when not holding recompute checkpoint memory
        if recompute is not None:
            pair_packed = None
            pair_len = None
            u_max = 0
        ctx.save_for_backward(qc, kc, vc, g_blksc, loc, hic, bf_c, bl_c, o, lse, pair_packed, pair_len)
        ctx.scale = scale
        ctx.group = Hq // Hkv
        ctx.block_size = block_size
        ctx.u_max = u_max
        return o if o.dtype == q.dtype else o.to(q.dtype)

    @staticmethod
    def compute_forward(qc, kc, vc, g_blksc, loc, hic, bf_c, bl_c, scale, block_size):
        o, lse, _, _, _ = _QSADirectBlockAttn.compute_forward_v2(
            qc, kc, vc, g_blksc, loc, hic, bf_c, bl_c, scale, block_size
        )
        return o, lse

    @staticmethod
    def compute_forward_v2(qc, kc, vc, g_blksc, loc, hic, bf_c, bl_c, scale, block_size):
        T, Hq, D = qc.shape
        Hkv = kc.shape[1]
        group = Hq // Hkv
        W = g_blksc.shape[1]
        if T == 0:
            o = torch.empty(T, Hq, D, device=qc.device, dtype=qc.dtype)
            lse = torch.empty(Hq, T, device=qc.device, dtype=torch.float32)
            return o, lse, None, None, 0

        if _can_use_pair_v2(T, W, group, block_size, bf_c.shape[0]):
            pair_packed, pair_len, u_max = _build_pair_packed_blocks(g_blksc, bf_c.shape[0])
            o = torch.empty(T, Hq, D, device=qc.device, dtype=qc.dtype)
            lse = torch.empty(Hq, T, device=qc.device, dtype=torch.float32)
            m_tile = max(16, triton.next_power_of_2(2 * group))
            bk_blks = 16 if block_size == 4 else max(1, 64 // block_size)
            bk = bk_blks * block_size
            n_pairs = (T + 1) // 2
            _qsa_pair_fwd_v2_kernel[(n_pairs, Hkv)](
                qc,
                kc,
                vc,
                pair_packed,
                pair_len,
                loc,
                hic,
                bf_c,
                bl_c,
                o,
                lse,
                qc.stride(0),
                qc.stride(1),
                kc.stride(0),
                kc.stride(1),
                vc.stride(0),
                vc.stride(1),
                o.stride(0),
                o.stride(1),
                T,
                u_max,
                scale,
                GROUP=group,
                M=m_tile,
                D=D,
                BLK=block_size,
                BK_BLKS=bk_blks,
                BK=bk,
                num_warps=4,
                num_stages=2,
            )
            return o, lse, pair_packed, pair_len, u_max

        g_pad = max(16, triton.next_power_of_2(group))
        bk_blks = max(1, 128 // block_size)
        bk = bk_blks * block_size
        o = torch.empty(T, Hq, D, device=qc.device, dtype=torch.float32)
        lse = torch.empty(Hq, T, device=qc.device, dtype=torch.float32)
        _qsa_direct_fwd_kernel[(T, Hkv)](
            qc,
            kc,
            vc,
            g_blksc,
            loc,
            hic,
            bf_c,
            bl_c,
            o,
            lse,
            qc.stride(0),
            qc.stride(1),
            kc.stride(0),
            kc.stride(1),
            vc.stride(0),
            vc.stride(1),
            g_blksc.stride(0),
            o.stride(0),
            o.stride(1),
            T,
            W,
            scale,
            GROUP=group,
            G_PAD=g_pad,
            D=D,
            BLK=block_size,
            BK_BLKS=bk_blks,
            BK=bk,
            num_warps=4,
            num_stages=2,
        )
        return o, lse, None, None, 0

    @staticmethod
    def backward(ctx, grad_out):
        qc, kc, vc, g_blksc, loc, hic, bf_c, bl_c, o, lse, pair_packed, pair_len = ctx.saved_tensors
        T, Hq, D = qc.shape
        Hkv = kc.shape[1]
        group = ctx.group
        block_size = ctx.block_size
        W = g_blksc.shape[1]
        do = grad_out.contiguous().to(qc.dtype)
        delta = (do.float() * o.float()).sum(-1).transpose(0, 1).contiguous()
        dk = torch.zeros(kc.shape, device=kc.device, dtype=torch.float32)
        dv = torch.zeros(vc.shape, device=vc.device, dtype=torch.float32)
        if T == 0:
            dq = torch.empty(T, Hq, D, device=qc.device, dtype=qc.dtype)
            return (dq, dk.to(kc.dtype), dv.to(vc.dtype)) + (None, ) * 8

        if _can_use_pair_v2(T, W, group, block_size, bf_c.shape[0]):
            if pair_packed is None:
                pair_packed, pair_len, u_max = _build_pair_packed_blocks(g_blksc, bf_c.shape[0])
            else:
                u_max = ctx.u_max
            dq = torch.empty(T, Hq, D, device=qc.device, dtype=qc.dtype)
            m_tile = max(16, triton.next_power_of_2(2 * group))
            bk_blks = 16 if block_size == 4 else max(1, 64 // block_size)
            bk = bk_blks * block_size
            n_pairs = (T + 1) // 2
            _qsa_pair_dq_v2_kernel[(n_pairs, Hkv)](
                qc,
                kc,
                vc,
                pair_packed,
                pair_len,
                loc,
                hic,
                bf_c,
                bl_c,
                lse,
                do,
                delta,
                dq,
                qc.stride(0),
                qc.stride(1),
                kc.stride(0),
                kc.stride(1),
                vc.stride(0),
                vc.stride(1),
                do.stride(0),
                do.stride(1),
                dq.stride(0),
                dq.stride(1),
                T,
                u_max,
                ctx.scale,
                GROUP=group,
                M=m_tile,
                D=D,
                BLK=block_size,
                BK_BLKS=bk_blks,
                BK=bk,
                num_warps=4,
                num_stages=2,
            )
            del pair_packed, pair_len
        else:
            dq_fp32 = torch.empty(T, Hq, D, device=qc.device, dtype=torch.float32)
            g_pad = max(16, triton.next_power_of_2(group))
            bk_blks = max(1, 32 // block_size)
            bk = bk_blks * block_size
            _qsa_direct_dq_kernel[(T, Hkv)](
                qc,
                kc,
                vc,
                g_blksc,
                loc,
                hic,
                bf_c,
                bl_c,
                lse,
                do,
                delta,
                dq_fp32,
                qc.stride(0),
                qc.stride(1),
                kc.stride(0),
                kc.stride(1),
                vc.stride(0),
                vc.stride(1),
                g_blksc.stride(0),
                do.stride(0),
                do.stride(1),
                dq_fp32.stride(0),
                dq_fp32.stride(1),
                T,
                W,
                ctx.scale,
                GROUP=group,
                G_PAD=g_pad,
                D=D,
                BLK=block_size,
                BK_BLKS=bk_blks,
                BK=bk,
                num_warps=4,
                num_stages=2,
            )
            dq = dq_fp32.to(qc.dtype)

        if _can_use_super_dkdv_v2(T, W, block_size):
            super_blks = min(8, 32 // block_size)
            sb_tok = super_blks * block_size
            csr_edges, task_sb, task_start, task_end, task_split = _build_super_block_csr_tasks(
                g_blksc, bf_c.shape[0], super_blks
            )
            if task_sb.numel() > 0:
                bq_q = max(1, 64 // group)
                m_tile = triton.next_power_of_2(max(16, bq_q * group))
                _qsa_super_dkdv_v2_kernel[(task_sb.numel(), Hkv)](
                    qc,
                    kc,
                    vc,
                    loc,
                    hic,
                    bf_c,
                    bl_c,
                    csr_edges,
                    task_sb,
                    task_start,
                    task_end,
                    task_split,
                    lse,
                    do,
                    delta,
                    dk,
                    dv,
                    qc.stride(0),
                    qc.stride(1),
                    kc.stride(0),
                    kc.stride(1),
                    vc.stride(0),
                    vc.stride(1),
                    do.stride(0),
                    do.stride(1),
                    dk.stride(0),
                    dk.stride(1),
                    dv.stride(0),
                    dv.stride(1),
                    T,
                    bf_c.shape[0],
                    ctx.scale,
                    GROUP=group,
                    D=D,
                    BLK=block_size,
                    SUPER=super_blks,
                    SB_TOK=sb_tok,
                    BQ_Q=bq_q,
                    M=m_tile,
                    num_warps=4,
                    num_stages=3,
                )
        else:
            csr_q, task_blk, task_start, task_end, task_split = _build_block_csr_tasks(g_blksc, bf_c.shape[0])
            if task_blk.numel() > 0:
                blk_pad = max(16, triton.next_power_of_2(block_size))
                bq_q = max(1, 64 // group)
                m_tile = triton.next_power_of_2(max(16, bq_q * group))
                _qsa_direct_dkdv_kernel[(task_blk.numel(), Hkv)](
                    qc,
                    kc,
                    vc,
                    loc,
                    hic,
                    bf_c,
                    bl_c,
                    csr_q,
                    task_blk,
                    task_start,
                    task_end,
                    task_split,
                    lse,
                    do,
                    delta,
                    dk,
                    dv,
                    qc.stride(0),
                    qc.stride(1),
                    kc.stride(0),
                    kc.stride(1),
                    vc.stride(0),
                    vc.stride(1),
                    do.stride(0),
                    do.stride(1),
                    dk.stride(0),
                    dk.stride(1),
                    dv.stride(0),
                    dv.stride(1),
                    T,
                    ctx.scale,
                    GROUP=group,
                    D=D,
                    BLK=block_size,
                    BLK_PAD=blk_pad,
                    BQ_Q=bq_q,
                    M=m_tile,
                    num_warps=4,
                    num_stages=3,
                )
        return (dq, dk.to(kc.dtype), dv.to(vc.dtype)) + (None, ) * 8


def qsa_direct_block_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g_blks: Tensor,
    lo: Tensor,
    hi: Tensor,
    block_first: Tensor,
    block_last: Tensor,
    scale: float,
    block_size: int = 4,
    recompute: QSARecomputeState | None = None,
) -> Tensor:
    """Direct block-gather QSA attention over global block IDs ``[T, W]`` (``-1`` pad)."""
    return _QSADirectBlockAttn.apply(q, k, v, g_blks, lo, hi, block_first, block_last, scale, block_size, recompute)
