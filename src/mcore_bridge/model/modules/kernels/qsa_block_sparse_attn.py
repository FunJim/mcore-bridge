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
    T_i64 = T.to(tl.int64)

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

        saved = recompute.saved if recompute is not None else None
        if saved is None or recompute.verify:
            o, lse = _QSADirectBlockAttn.compute_forward(qc, kc, vc, g_blksc, loc, hic, bf_c, bl_c, scale, block_size)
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

        ctx.save_for_backward(qc, kc, vc, g_blksc, loc, hic, bf_c, bl_c, o, lse)
        ctx.scale = scale
        ctx.group = Hq // Hkv
        ctx.block_size = block_size
        return o.to(q.dtype)

    @staticmethod
    def compute_forward(qc, kc, vc, g_blksc, loc, hic, bf_c, bl_c, scale, block_size):
        T, Hq, D = qc.shape
        Hkv = kc.shape[1]
        group = Hq // Hkv
        g_pad = max(16, triton.next_power_of_2(group))
        bk_blks = max(1, 128 // block_size)
        bk = bk_blks * block_size
        o = torch.empty(T, Hq, D, device=qc.device, dtype=torch.float32)
        lse = torch.empty(Hq, T, device=qc.device, dtype=torch.float32)
        if T == 0:
            return o, lse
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
            g_blksc.shape[1],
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
        return o, lse

    @staticmethod
    def backward(ctx, grad_out):
        qc, kc, vc, g_blksc, loc, hic, bf_c, bl_c, o, lse = ctx.saved_tensors
        T, Hq, D = qc.shape
        Hkv = kc.shape[1]
        group = ctx.group
        block_size = ctx.block_size
        do = grad_out.contiguous().to(qc.dtype)
        delta = (do.float() * o.float()).sum(-1).transpose(0, 1).contiguous()
        dq = torch.empty(T, Hq, D, device=qc.device, dtype=torch.float32)
        dk = torch.zeros(kc.shape, device=kc.device, dtype=torch.float32)
        dv = torch.zeros(vc.shape, device=vc.device, dtype=torch.float32)
        if T == 0:
            return (dq.to(qc.dtype), dk.to(kc.dtype), dv.to(vc.dtype)) + (None, ) * 8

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
            dq,
            qc.stride(0),
            qc.stride(1),
            kc.stride(0),
            kc.stride(1),
            vc.stride(0),
            vc.stride(1),
            g_blksc.stride(0),
            do.stride(0),
            do.stride(1),
            dq.stride(0),
            dq.stride(1),
            T,
            g_blksc.shape[1],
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
        return (dq.to(qc.dtype), dk.to(kc.dtype), dv.to(vc.dtype)) + (None, ) * 8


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
