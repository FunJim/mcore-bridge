# Copyright (c) ModelScope Contributors. All rights reserved.
"""QSA sparse attention glue around the vendored triton kernel (``qsa_block_sparse_attn.py``).

The kernel handles thd packing and CP>1 (TE rejects arbitrary masks under thd and never gathers
keys across CP); sbhd with CP==1 uses the indexer's bool mask on TE. ``QSA_SPARSE_KERNEL=0``
disables the kernel (full attention under thd/CP>1, bool mask otherwise).
"""
import torch

from mcore_bridge.utils import get_env_args, get_logger

from .qsa_block_sparse_attn import (
    build_bitpacked_sel,
    build_compact_global_blocks,
    compact_bitmap,
    qsa_block_sparse_attention,
    qsa_direct_block_attention,
    use_qsa_direct_block_kernel,
)

logger = get_logger()

QSA_SPARSE_KERNEL_ENV = 'QSA_SPARSE_KERNEL'

try:
    import triton  # noqa: F401  (import guard for the vendored kernel)
    HAVE_TRITON = True
except Exception:  # pragma: no cover - triton absent
    HAVE_TRITON = False


def use_qsa_sparse_kernel() -> bool:
    return get_env_args(QSA_SPARSE_KERNEL_ENV, bool, True)


def qsa_sparse_supported(head_dim: int) -> bool:
    """Whether the sparse kernel can run for this head dim.

    Triton must be importable, ``head_dim`` must be a power of two (the kernel tiles
    the head with ``tl.arange`` blocks), and the kernel must not be disabled via
    ``QSA_SPARSE_KERNEL=0``.
    """
    if not use_qsa_sparse_kernel():
        return False
    if not HAVE_TRITON or head_dim <= 0 or (head_dim & (head_dim - 1)):
        return False
    if not torch.cuda.is_available():
        logger.warning_once('The QSA sparse kernel is only tested on CUDA GPUs and may fail to compile on '
                            'this device. If you hit triton compile errors, set '
                            f'{QSA_SPARSE_KERNEL_ENV}=0 to disable it (QSA then falls back to full '
                            'attention under packing/CP, and to the bool-mask path otherwise).')
    return True


def _cp_query_global_positions(seq_len: int, cp_size: int, cp_rank: int, device) -> torch.Tensor:
    """This CP rank's logical token positions under mcore zigzag sharding.

    Matches ``split_cp_inputs`` / ``rope_utils.get_pos_emb_on_this_cp_rank``: the
    sequence is viewed as ``2 * cp_size`` chunks and the rank owns the
    ``cp_rank``-th front chunk plus its mirrored back chunk.
    """
    chunk = seq_len // (2 * cp_size)
    front = torch.arange(cp_rank * chunk, (cp_rank + 1) * chunk, device=device, dtype=torch.int64)
    back_chunk = 2 * cp_size - cp_rank - 1
    back = torch.arange(back_chunk * chunk, (back_chunk + 1) * chunk, device=device, dtype=torch.int64)
    return torch.cat((front, back), dim=0)


def _cp_query_global_positions_thd(cu_seqlens: torch.Tensor, cp_size: int, cp_rank: int, device) -> torch.Tensor:
    """Local packed-token positions per sample under zigzag thd CP sharding.

    Each sample is padded to a multiple of ``2 * cp_size`` by the data pipeline;
    the rank owns the ``cp_rank``-th front chunk and the mirrored back chunk of
    every sample (the same partition ``split_cp_inputs`` applies per sample).
    """
    cu = cu_seqlens.to(device=device, dtype=torch.int64)
    starts, ends = cu[:-1], cu[1:]
    half = (ends - starts) // (2 * cp_size)  # per-sample chunk length
    # front chunk cp_rank; back chunk (2*cp-1-cp_rank), whose start is
    # ends - (cp_rank+1)*half since it is the (cp_rank+1)-th chunk from the end
    seg_starts = torch.stack((starts + cp_rank * half, ends - (cp_rank + 1) * half), dim=1).reshape(-1)
    seg_lens = torch.stack((half, half), dim=1).reshape(-1)
    nz = seg_lens > 0
    seg_starts, seg_lens = seg_starts[nz], seg_lens[nz]
    seg_ids = torch.repeat_interleave(torch.arange(seg_lens.numel(), device=device), seg_lens)
    offsets = torch.arange(int(seg_lens.sum().item()), device=device)
    offsets = offsets - torch.repeat_interleave(torch.cumsum(seg_lens, 0) - seg_lens, seg_lens)
    return seg_starts.index_select(0, seg_ids) + offsets


def _cp_gathered_to_logical_order(seq_len: int, cp_size: int, device) -> torch.Tensor:
    """Index restoring rank-major gathered chunks to logical order: applying
    ``gathered[idx]`` yields the same layout as ``_undo_attention_load_balancing``
    (the inverse of ``split_cp_inputs``)."""
    chunk = seq_len // (2 * cp_size)
    order = [2 * i for i in range(cp_size)] + [2 * cp_size - 2 * i - 1 for i in range(cp_size)]
    return torch.cat([torch.arange(c * chunk, (c + 1) * chunk, device=device) for c in order])


def _align_cu_seqlens(cu, total: int):
    """Return ``cu`` ending at ``total``, accepting a missing leading 0 or a batch
    offset; ``None`` when it cannot describe ``total`` tokens."""
    cu = cu.reshape(-1).to(dtype=torch.long)
    if cu.numel() > 0 and int(cu[0]) != 0:
        if int(cu[-1]) == total:
            cu = torch.cat([cu.new_zeros(1), cu])
        elif int(cu[-1]) - int(cu[0]) == total:
            cu = cu - cu[0]
    if not (cu.numel() > 1 and int(cu[-1]) == total):
        return None
    return cu


def _packed_cu_seqlens(packed_seq_params, total: int):
    """Resolve the ``cu_seqlens`` matching ``total`` packed tokens; padded first (it is
    the pack space CP gathers into)."""
    if packed_seq_params is None:
        raise ValueError('QSA packed attention needs packed_seq_params.cu_seqlens_q to place every '
                         f'sequence on its own block grid, but none was passed for {total} tokens.')
    for name in ('cu_seqlens_q_padded', 'cu_seqlens_q'):
        cu = getattr(packed_seq_params, name, None)
        if cu is None:
            continue
        aligned = _align_cu_seqlens(cu, total)
        if aligned is not None:
            return aligned
    raise ValueError(f'QSA cannot align cu_seqlens with the {total} tokens it is about to attend: '
                     f'cu_seqlens_q={getattr(packed_seq_params, "cu_seqlens_q", None)}, '
                     f'cu_seqlens_q_padded={getattr(packed_seq_params, "cu_seqlens_q_padded", None)}.')


class _PackedBlockLayout:
    """Per-sequence block grid: block ``m`` covers ``[start + m*R, start + (m+1)*R)``
    and ids form one global numbering of size ``sum(ceil(len_d / R))``; the exact
    per-block token spans feed the kernel's tile map.
    """

    def __init__(self, cu_seqlens, compress_ratio: int, device):
        cu = cu_seqlens.to(device=device, dtype=torch.long)
        lengths = cu[1:] - cu[:-1]
        if lengths.numel() == 0 or bool((lengths < 0).any()):
            raise ValueError(f'QSA block layout needs non-negative sequence lengths, got cu={cu.tolist()}')
        blocks_per_seq = -(-lengths // compress_ratio)
        self.num_blocks = int(blocks_per_seq.sum().item())
        if self.num_blocks == 0:
            raise ValueError('QSA block layout needs at least one non-empty sequence.')
        seq_block_start = torch.cat([blocks_per_seq.new_zeros(1), blocks_per_seq.cumsum(0)[:-1]])
        seq_token_start = cu[:-1]
        # per token: its sequence start and that sequence's first block id
        seg = torch.repeat_interleave(torch.arange(lengths.numel(), device=device), lengths)
        self.token_start = seq_token_start.index_select(0, seg)
        self.token_block_start = seq_block_start.index_select(0, seg)
        # per block: exact inclusive token span
        block_seq = torch.repeat_interleave(torch.arange(lengths.numel(), device=device), blocks_per_seq)
        block_local = torch.arange(self.num_blocks, device=device) - seq_block_start.index_select(0, block_seq)
        self.block_first_token = seq_token_start.index_select(0, block_seq) + block_local * compress_ratio
        self.block_last_token = torch.minimum(self.block_first_token + compress_ratio, cu[1:].index_select(
            0, block_seq)) - 1


def _block_form(indices, layout: _PackedBlockLayout, block_size: int):
    """Rows -> ``(sel, lo, hi, blk_base, tok_base, block_first, block_last)``: a
    token's block id is ``blk_base + (token - tok_base) // R`` and ``lo``/``hi`` is
    ``[sequence start, query position]`` (block membership supplies the holes)."""
    device = indices.device
    total = indices.shape[0]
    tok_base = layout.token_start.to(torch.int32)
    blk_base = layout.token_block_start.to(torch.int32)
    sel = build_bitpacked_sel(indices, blk_base, tok_base, layout.num_blocks, block_size)
    lo = tok_base
    hi = torch.arange(total, dtype=torch.int32, device=device)
    return (sel, lo, hi, blk_base, tok_base, layout.block_first_token.to(torch.int32),
            layout.block_last_token.to(torch.int32))


def _try_token_indices_to_global_blocks(indices: torch.Tensor, layout: _PackedBlockLayout, block_size: int):
    """Fast-path block-ID extraction when ``indices`` is laid out as ``W`` disjoint
    ``block_size``-token blocks (as produced by ``QSAIndexer``). Returns ``None`` to
    fall back to the bitmap path for arbitrary unaligned token selections.
    """
    T, K = indices.shape
    if K == 0 or K % block_size != 0:
        return None
    W = K // block_size
    grouped = indices.contiguous().view(T, W, block_size)
    col0 = grouped[:, :, 0]
    col0_valid = col0 >= 0
    tok_base = layout.token_start.unsqueeze(1)
    if get_env_args('QSA_DEBUG_CHECKS', bool, False):
        valid = grouped >= 0
        if bool((valid & ~col0_valid.unsqueeze(-1)).any()):
            return None
        if bool((col0_valid & (((col0 - tok_base) % block_size) != 0)).any()):
            return None
        offs = torch.arange(block_size, device=indices.device, dtype=indices.dtype)
        if bool((valid & ((grouped - col0.unsqueeze(-1)) != offs)).any()):
            return None
    blk_base = layout.token_block_start.unsqueeze(1)
    g_blks = torch.where(col0_valid, blk_base + (col0 - tok_base) // block_size, -1).to(torch.int32)
    return g_blks


def _get_or_build_qsa_cp_thd_cache(packed_seq_params, total_kv: int, cp_size: int, cp_rank: int,
                                   block_size: int, device):
    """Build and cache ``(cu_q, q_pos, kv_reorder, layout, q_pos_i, starts, bases, bf_i, bl_i)``
    once per microbatch on ``packed_seq_params``, shared across all QSA layers and recomputes.
    Eliminates redundant 262K ``argsort`` + ``_PackedBlockLayout`` rebuilds and D2H syncs.
    """
    if packed_seq_params is not None:
        cu_src = getattr(packed_seq_params, 'cu_seqlens_q_padded', None)
        if cu_src is None:
            cu_src = getattr(packed_seq_params, 'cu_seqlens_q', None)
        if cu_src is not None:
            cache_key = (
                id(cu_src),
                int(cu_src.data_ptr()),
                int(getattr(cu_src, '_version', 0)),
                int(total_kv),
                int(cp_size),
                int(cp_rank),
                int(block_size),
                str(device),
            )
            cached = getattr(packed_seq_params, '_qsa_cp_thd_cache', None)
            if cached is not None and cached[0] == cache_key:
                return cached[1]

    cu_q = _packed_cu_seqlens(packed_seq_params, total_kv)
    q_pos = _cp_query_global_positions_thd(cu_q, cp_size, cp_rank, device)
    gathered_pos = torch.cat([_cp_query_global_positions_thd(cu_q, cp_size, r, device) for r in range(cp_size)])
    kv_reorder = torch.argsort(gathered_pos)
    layout = _PackedBlockLayout(cu_q, block_size, device)
    q_pos_i = q_pos.to(device=device, dtype=torch.int32)
    starts = layout.token_start[q_pos].to(torch.int32)
    bases = layout.token_block_start[q_pos].to(torch.int32)
    bf_i = layout.block_first_token.to(torch.int32)
    bl_i = layout.block_last_token.to(torch.int32)
    bundle = (cu_q, q_pos, kv_reorder, layout, q_pos_i, starts, bases, bf_i, bl_i)
    if packed_seq_params is not None and cu_src is not None:
        try:
            packed_seq_params._qsa_cp_thd_cache = (cache_key, bundle)
        except Exception:
            pass
    return bundle


def _compact_attention(query, key, value, ids, q_pos, cu, scale, ratio, recompute=None, cached_bundle=None):
    """Retain the original 64-row query tiles in order, omitting entirely remote tiles."""
    if ids.shape[0] != query.shape[0] or len(q_pos) != ids.shape[0]:
        raise ValueError('Expected one compact selection per local query')
    total = key.shape[0]
    device = query.device
    if cached_bundle is not None:
        _, _, _, layout, q_pos_i, starts, bases, bf_i, bl_i = cached_bundle
    else:
        layout = _PackedBlockLayout(cu, ratio, device)
        q_pos_i = q_pos.to(device=device, dtype=torch.int32)
        starts = layout.token_start[q_pos].to(torch.int32)
        bases = layout.token_block_start[q_pos].to(torch.int32)
        bf_i = layout.block_first_token.to(torch.int32)
        bl_i = layout.block_last_token.to(torch.int32)
    if use_qsa_direct_block_kernel() and query.is_cuda and ratio <= 16 and (ratio & (ratio - 1)) == 0:
        g_blks = build_compact_global_blocks(ids, starts, q_pos_i, bases, layout.num_blocks, ratio)
        return qsa_direct_block_attention(
            query,
            key,
            value,
            g_blks,
            starts,
            q_pos_i,
            bf_i,
            bl_i,
            scale,
            ratio,
            recompute,
        )
    tiles, inverse = torch.unique_consecutive(q_pos // 64, return_inverse=True)
    rows = inverse * 64 + q_pos % 64
    positions = (tiles[:, None] * 64 + torch.arange(64, device=device)).flatten().clamp_max_(total - 1)
    starts = layout.token_start[positions].int()
    bases = layout.token_block_start[positions].int()
    positions = positions.int()
    sel = compact_bitmap(ids, rows, positions, starts, bases, layout.num_blocks, ratio)
    packed_q = query.new_zeros((len(positions), *query.shape[1:])).index_copy(0, rows, query)
    result = qsa_block_sparse_attention(packed_q, key, value, sel, starts, positions, bases, starts,
                                        layout.block_first_token.int(), layout.block_last_token.int(), scale, ratio,
                                        recompute)
    return result.index_select(0, rows)


def qsa_sparse_attention_thd(q, k, v, indices, cu_seqlens, scale, block_size):
    """``q`` [T, Hq, D], ``k``/``v`` [S, Hkv, D], ``indices`` [T, K] (-1 pad).

    ``cu_seqlens`` gives every sequence's start (``_PackedBlockLayout``). ``block_size``
    must be the indexer's ``compress_ratio``: a different value silently changes which
    keys are attended.
    """
    if not HAVE_TRITON or q.device.type == 'cpu':
        raise RuntimeError('QSA sparse attention requires triton and accelerator tensors '
                           f'(HAVE_TRITON={HAVE_TRITON}, device={q.device.type}). This path is only '
                           'selected for packing (thd) or CP>1, where no dense fallback is correct.')
    if q.shape[-1] & (q.shape[-1] - 1):
        raise RuntimeError(f'QSA sparse attention needs a power-of-two head dim, got {q.shape[-1]}.')
    if q.shape[0] != k.shape[0]:
        raise ValueError(f'Full packed token indices need len(q) == len(k), got {q.shape[0]} vs {k.shape[0]}.')
    cu = _align_cu_seqlens(cu_seqlens, q.shape[0]) if cu_seqlens is not None else None
    if cu is None:
        raise ValueError(f'QSA packed attention needs cu_seqlens whose last entry is {q.shape[0]}, '
                         f'got {None if cu_seqlens is None else cu_seqlens.tolist()}.')
    layout = _PackedBlockLayout(cu, block_size, q.device)
    if use_qsa_direct_block_kernel() and block_size <= 16 and (block_size & (block_size - 1)) == 0:
        g_blks = _try_token_indices_to_global_blocks(indices, layout, block_size)
        if g_blks is not None:
            tok_base = layout.token_start.to(torch.int32)
            hi = torch.arange(q.shape[0], dtype=torch.int32, device=q.device)
            return qsa_direct_block_attention(
                q,
                k,
                v,
                g_blks,
                tok_base,
                hi,
                layout.block_first_token.to(torch.int32),
                layout.block_last_token.to(torch.int32),
                scale,
                block_size,
            )
    sel, lo, hi, blk_base, tok_base, block_first, block_last = _block_form(indices.contiguous(), layout, block_size)
    return qsa_block_sparse_attention(q, k, v, sel, lo, hi, blk_base, tok_base, block_first, block_last, scale,
                                      block_size)


def qsa_sparse_attention(q, k, v, indices, scale, block_size, cu_seqlens=None):
    """QSA sparse attention over mcore layouts.

    sbhd: ``q`` [s, b, Hq, D], ``k``/``v`` [s, b, Hkv, D], ``indices``
        [b, s, K] in per-sample sequence space (each sample is one sequence).
    thd:  ``q`` [T, Hq, D], ``k``/``v`` [T, Hkv, D], ``indices`` [T, K] in
        pack space, with ``cu_seqlens`` giving the document boundaries.

    Raises rather than returning ``None``: the caller only reaches here for
    packing or CP>1, and for those a dense fallback would silently diverge from
    sparse inference.
    """
    if q.dim() == 3:
        return qsa_sparse_attention_thd(q, k, v, indices, cu_seqlens, scale, block_size)
    if q.dim() != 4:
        raise ValueError(f'qsa_sparse_attention expected 3D (thd) or 4D (sbhd) q, got {tuple(q.shape)}')
    s, b, hq, d = q.shape
    sk = k.shape[0]
    q_f = q.permute(1, 0, 2, 3).reshape(b * s, hq, d)
    k_f = k.permute(1, 0, 2, 3).reshape(b * sk, *k.shape[2:])
    v_f = v.permute(1, 0, 2, 3).reshape(b * sk, *v.shape[2:])
    # batch-major flattening: token t = r * sk + p, one sequence per sample
    off = torch.arange(b, device=q.device).view(b, 1, 1) * sk
    idx_f = torch.where(indices >= 0, indices + off, indices.new_full((), -1)).reshape(b * s, -1)
    cu = torch.arange(b + 1, device=q.device, dtype=torch.int64) * sk
    out_f = qsa_sparse_attention_thd(q_f, k_f, v_f, idx_f, cu, scale, block_size)
    return out_f.view(b, s, hq, d).permute(1, 0, 2, 3)


class QSASparseCoreAttention(torch.nn.Module):
    """Drop-in ``core_attention`` running the QSA sparse triton kernel.

    Selection travels in ``attention_mask`` as global token indices or compact local int32
    block IDs. Bool/None masks fall through to the wrapped core_attention.

    Under CP (``cp_comm_type=all_gather``) k/v are gathered and restored to logical order,
    indices are sliced to local query rows, and the gather's backward reduce-scatters dk/dv.
    """

    def __init__(self, core_attention, config, softmax_scale=None):
        super().__init__()
        self.core_attention = core_attention
        # None -> resolved to 1/sqrt(head_dim) at call time, matching TE.
        self.softmax_scale = softmax_scale
        self.config = config
        # block_size must equal the indexer's compress_ratio: the kernel tests selection
        # membership per block of that many consecutive tokens.
        self.block_size = config.indexer_compress_ratio
        if not self.block_size:
            raise ValueError('QSASparseCoreAttention needs config.indexer_compress_ratio to size the '
                             f'kernel block grid, got {self.block_size!r}.')

    def forward(self,
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=None,
                attention_bias=None,
                packed_seq_params=None,
                **kwargs):
        if attention_mask is not None and attention_mask.dtype in (torch.int32, torch.int64):
            scale = self.softmax_scale if self.softmax_scale is not None else query.shape[-1]**-0.5
            cp_size = self.config.context_parallel_size
            # Under CP the local query is only a shard, so _forward_cp resolves its own cu.
            cu = _packed_cu_seqlens(packed_seq_params, query.shape[0]) \
                if query.dim() == 3 and cp_size == 1 else None
            if cp_size > 1:
                out = self._forward_cp(query, key, value, attention_mask, scale, packed_seq_params, cu)
            else:
                out = qsa_sparse_attention(query, key, value, attention_mask, scale, self.block_size, cu_seqlens=cu)
            # sbhd: flatten heads to [s, b, h*d] like mcore's core attention;
            # thd stays [t, h, d] (mcore reshapes it itself).
            if out.dim() == 4:
                out = out.reshape(out.shape[0], out.shape[1], -1)
            return out
        return self.core_attention(
            query,
            key,
            value,
            attention_mask,
            attn_mask_type=attn_mask_type,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
            **kwargs)

    def _forward_cp(self, query, key, value, indices, scale, packed_seq_params, cu_q):
        from megatron.core import mpu
        from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
        cp_size = mpu.get_context_parallel_world_size()
        cp_rank = mpu.get_context_parallel_rank()
        device = query.device
        thd = query.dim() == 3
        cached_bundle = None
        if thd:
            # the gathered k/v live in the padded pack space, so the query
            # positions must come from the padded cu as well
            total_kv = key.shape[0] * cp_size
            if cu_q is None:
                cached_bundle = _get_or_build_qsa_cp_thd_cache(
                    packed_seq_params, total_kv, cp_size, cp_rank, self.block_size, device
                )
                cu_q, q_pos, kv_reorder = cached_bundle[0], cached_bundle[1], cached_bundle[2]
            else:
                q_pos = _cp_query_global_positions_thd(cu_q, cp_size, cp_rank, device)
                gathered_pos = torch.cat([_cp_query_global_positions_thd(cu_q, cp_size, r, device) for r in range(cp_size)])
                kv_reorder = torch.argsort(gathered_pos)
        else:
            sq, b = query.shape[0], query.shape[1]
            q_pos = _cp_query_global_positions(sq * cp_size, cp_size, cp_rank, device)
            kv_reorder = _cp_gathered_to_logical_order(sq * cp_size, cp_size, device)
        # Gather k/v with a DIFFERENTIABLE all-gather (backward reduce-scatters dk/dv) and undo
        # the zigzag shard; raw torch.distributed.all_gather is not differentiable.
        cp_group = mpu.get_context_parallel_group()
        kv_reorder_t = kv_reorder

        def _gather_full(t):
            g = gather_from_sequence_parallel_region(t, tensor_parallel_output_grad=True, group=cp_group)
            return g.index_select(0, kv_reorder_t)

        key_full = _gather_full(key)
        value_full = _gather_full(value)
        if thd and cached_bundle is None and int(cu_q[-1]) != key_full.shape[0]:
            raise ValueError(f'QSA thd CP: cu_seqlens ends at {int(cu_q[-1])} but the gathered keys have '
                             f'{key_full.shape[0]} tokens; packed_seq_params do not match this shard.')
        if thd:
            if indices.dtype == torch.int32 and indices.shape[0] == query.shape[0]:
                return _compact_attention(query, key_full, value_full, indices, q_pos, cu_q, scale, self.block_size,
                                          getattr(packed_seq_params, 'qsa_recompute', None),
                                          cached_bundle=cached_bundle)
            local_idx = indices[q_pos]
            out_full = qsa_sparse_attention(
                *self._scatter_q_to_full(query, key_full, value_full, local_idx, q_pos),
                scale,
                self.block_size,
                cu_seqlens=cu_q)
            return out_full.index_select(0, q_pos)
        # sbhd: token-space kernel on the batch-major flattening (t = r*sk + p)
        local_idx = indices[:, q_pos]
        sk = key_full.shape[0]
        k_f = key_full.permute(1, 0, 2, 3).reshape(b * sk, key_full.shape[2], key_full.shape[3])
        v_f = value_full.permute(1, 0, 2, 3).reshape(b * sk, value_full.shape[2], value_full.shape[3])
        off = torch.arange(b, device=device).view(b, 1, 1) * sk
        idx_f = torch.where(local_idx >= 0, local_idx + off, local_idx.new_full((), -1)).reshape(sq * b, -1)
        q_f = query.permute(1, 0, 2, 3).reshape(sq * b, query.shape[2], query.shape[3])
        # batch-major token ids of this rank's rows: sample r contributes q_pos + r*sk
        rows = (q_pos[None, :] + torch.arange(b, device=device).view(b, 1) * sk).reshape(-1)
        # each sample is one sequence of length sk in the flattened buffer
        cu = torch.arange(b + 1, device=device, dtype=torch.int64) * sk
        out_f = qsa_sparse_attention(
            *self._scatter_q_to_full(q_f, k_f, v_f, idx_f, rows), scale, self.block_size, cu_seqlens=cu)
        out_f = out_f.index_select(0, rows)
        return out_f.view(b, sq, query.shape[2], query.shape[3]).permute(1, 0, 2, 3)

    @staticmethod
    def _scatter_q_to_full(q, k, v, indices, rows):
        """Place ``q``/``indices`` rows at ``rows`` inside a len(k)-row buffer.

        index_copy keeps this differentiable: backward gathers the same rows, so the
        padded positions contribute no gradient.
        """
        n = k.shape[0]
        q_full = q.new_zeros((n, *q.shape[1:]))
        q_full = q_full.index_copy(0, rows, q)
        idx_full = indices.new_full((n, indices.shape[1]), -1)
        idx_full = idx_full.index_copy(0, rows, indices)
        return q_full, k, v, idx_full
