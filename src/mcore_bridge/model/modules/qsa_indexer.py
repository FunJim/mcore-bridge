# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import os
import torch
from megatron.core.extensions.transformer_engine import TELinear
from torch import nn

from mcore_bridge.utils import get_env_args

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAVE_TRITON = False

# Byte budget for the transient score tile: scoring is chunked over queries to avoid OOM.
# Tests monkeypatch this to compare chunked vs un-chunked selection.
_QSA_INDEX_SCORE_CHUNK_BYTES = 1024 * 1024 * 1024


class Qwen4ExpTextRMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-6, dtype=None, sequence_parallel: bool = False):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype))
        # Replicated across TP; reduce grads across TP when SP is on.
        self.weight.sequence_parallel = sequence_parallel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.float()
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + self.eps)
        # zero-centered: (1 + w), and Qwen4ExpText casts after scaling
        return (out * (1.0 + self.weight.float())).type_as(x)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _materialize_rope(freqs: torch.Tensor, seq_len: int, dtype: torch.dtype, mscale: float):
    """Materialize batch-aware RoPE cos/sin from mcore rotary angles: [s, freq_b, 1, rot] ->
    [freq_b, s, rot], matching ``_patch_apply_rotary_pos_emb``. Keeping ``freq_b`` as its own
    dim is what makes MRoPE correct (per-sample positions); flattening would fold batch into rot.
    """
    f = freqs[:seq_len].squeeze(2).permute(1, 0, 2)
    cos = (torch.cos(f) * mscale).to(dtype)
    sin = (torch.sin(f) * mscale).to(dtype)
    return cos, sin


def _stable_topk_indices(scores: torch.Tensor, k: int) -> torch.Tensor:
    order = torch.sort(scores, dim=-1, descending=True, stable=True).indices
    return order[..., :k]


def _packed_query_ranges(start, end, cp_size, cp_rank):
    """Query rows consumed by _cp_query_global_positions_thd in global pack coordinates."""
    if cp_size == 1 or (end - start) % (2 * cp_size):
        return ((start, end), )
    half = (end - start) // (2 * cp_size)
    front = start + cp_rank * half
    back = end - (cp_rank + 1) * half
    return ((front, front + half), (back, back + half))


if _HAVE_TRITON:

    @triton.jit
    def _fused_qsa_index_score_kernel(
        Q,
        K,
        VIS,
        OUT,
        stride_qt,
        stride_qh,
        stride_kb,
        stride_ot,
        Tq,
        Nb,
        inv_scale,
        HEADS: tl.constexpr,
        D: tl.constexpr,
        BQ: tl.constexpr,
        BK: tl.constexpr,
        MODE: tl.constexpr,
    ):
        """Fused multi-head ReLU-sum block scoring with causal tile skip.

        MODE: 0 = bf16/fp16 Tensor Core (exact on bf16/fp16 inputs, FP32 acc),
              1 = TF32 Tensor Core (FP32 acc),
              2 = IEEE FP32.
        """
        pid_q = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        offs_q = pid_q * BQ + tl.arange(0, BQ)
        offs_k = pid_k * BK + tl.arange(0, BK)
        qm = offs_q < Tq
        km = offs_k < Nb
        vis = tl.load(VIS + offs_q, mask=qm, other=0)
        if pid_k * BK >= tl.max(vis, axis=0):
            tl.store(
                OUT + offs_q[:, None] * stride_ot + offs_k[None, :],
                tl.full((BQ, BK), float('-inf'), tl.float32),
                mask=qm[:, None] & km[None, :],
            )
            return
        offs_d = tl.arange(0, D)
        kt = tl.load(K + offs_k[:, None] * stride_kb + offs_d[None, :], mask=km[:, None], other=0.0)
        if MODE == 0:
            if kt.dtype == tl.float32:
                kt = kt.to(tl.bfloat16)
        else:
            kt = kt.to(tl.float32)

        acc = tl.zeros((BQ, BK), tl.float32)
        for h_i in tl.static_range(HEADS):
            qt = tl.load(
                Q + offs_q[:, None] * stride_qt + h_i * stride_qh + offs_d[None, :],
                mask=qm[:, None],
                other=0.0,
            )
            if MODE == 0:
                if qt.dtype != kt.dtype:
                    qt = qt.to(kt.dtype)
                s = tl.dot(qt, tl.trans(kt))
            elif MODE == 1:
                s = tl.dot(qt.to(tl.float32), tl.trans(kt), input_precision='tf32')
            else:
                s = tl.dot(qt.to(tl.float32), tl.trans(kt), input_precision='ieee')
            acc += tl.maximum(s, 0.0)

        acc = acc * inv_scale
        acc = tl.where(km[None, :] & (offs_k[None, :] < vis[:, None]), acc, float('-inf'))
        tl.store(OUT + offs_q[:, None] * stride_ot + offs_k[None, :], acc, mask=qm[:, None] & km[None, :])

    @triton.jit
    def _qsa_stable_topk_keys_kernel(scores, keys, cols, n_elem, shift, BLOCK: tl.constexpr):
        off = (tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64))
        mask = off < n_elem
        bits = tl.load(scores + off, mask=mask, other=0.0).to(tl.uint32, bitcast=True)
        bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits).to(tl.uint32)
        ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
        key = (ordered.to(tl.int64) << shift) + (cols - 1 - (off % cols))
        tl.store(keys + off, key, mask=mask)


def _resolve_indexer_mode(q: torch.Tensor, block_keys: torch.Tensor) -> int:
    prec = os.environ.get('QSA_INDEXER_PRECISION', 'auto').strip().lower()
    if prec == 'auto':
        if q.dtype in (torch.bfloat16, torch.float16) and block_keys.dtype == q.dtype:
            return 0
        return 1
    if prec == 'bf16':
        return 0
    if prec == 'tf32':
        return 1
    if prec in ('fp32', 'ieee'):
        return 2
    raise ValueError(f'Unsupported QSA_INDEXER_PRECISION={prec!r}; expected auto|bf16|tf32|fp32')


@torch.no_grad()
def _score_packed_blocks_triton(q, block_keys, cu_seqlens, compress_ratio, block_topk, *, cp_size=1, cp_rank=0,
                                compact=False):
    """Fused Triton Tensor-Core block scorer + causal prefix pruning + fast Top-K.

    Returns ``None`` when disabled or unsupported so ``_score_packed_blocks`` falls
    back cleanly to the reference PyTorch implementation.
    """
    if not _HAVE_TRITON or os.environ.get('QSA_INDEXER_FUSED', '1') in ('0', 'false', 'False'):
        return None
    if not (q.is_cuda and block_keys.is_cuda):
        return None
    total, heads, dim = q.shape
    if dim < 16 or (dim & (dim - 1)) != 0 or heads < 1:
        return None
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    if not 0 <= cp_rank < cp_size:
        raise ValueError(f'Invalid context parallel rank {cp_rank} for size {cp_size}')

    mode = _resolve_indexer_mode(q, block_keys)
    stable_topk = os.environ.get('QSA_INDEXER_STABLE_TOPK', '0') in ('1', 'true', 'True')

    q_c = q if q.stride(-1) == 1 else q.contiguous()
    k_c = block_keys if block_keys.stride(-1) == 1 else block_keys.contiguous()
    k = min(block_topk, k_c.shape[0])
    device = q_c.device
    if compact:
        top_blocks = torch.full((total // cp_size, k), -1, dtype=torch.int32, device=device)
        keep = None
    else:
        top_blocks = torch.zeros(total, k, dtype=torch.long, device=device)
        keep = torch.zeros(total, k, dtype=torch.bool, device=device)

    boundaries = cu_seqlens.tolist()
    block_start = 0
    inv_scale = 1.0 / math.sqrt(dim)

    for doc_start, doc_end in zip(boundaries, boundaries[1:]):
        if compact and (doc_end - doc_start) % (2 * cp_size):
            raise ValueError('Packed QSA requires padded zigzag document lengths')
        local_start = doc_start // cp_size
        blocks = (doc_end - doc_start) // compress_ratio
        block_end = block_start + blocks
        if blocks and k:
            local_k = min(k, blocks)
            kd = k_c[block_start:block_end]
            # Cap query chunk at 4096 rows (and honor _QSA_INDEX_SCORE_CHUNK_BYTES if lowered)
            max_rows_budget = max(1, _QSA_INDEX_SCORE_CHUNK_BYTES // max(1, blocks * 4))
            q_chunk = min(4096, max_rows_budget)
            ranges = _packed_query_ranges(doc_start, doc_end, cp_size, cp_rank)
            for left, right in ranges:
                for qs in range(left, right, q_chunk):
                    qe = min(qs + q_chunk, right)
                    tq = qe - qs
                    width = max(local_k, (qe - doc_start) // compress_ratio)
                    vis = ((torch.arange(qs, qe, device=device, dtype=torch.int32) - doc_start + 1) // compress_ratio)
                    if width <= local_k:
                        # Every visible block fits inside local_k: no scoring or top-k needed.
                        sel = torch.arange(local_k, device=device, dtype=torch.int32).unsqueeze(0).expand(tq, local_k)
                    else:
                        sc = torch.empty((tq, width), device=device, dtype=torch.float32)
                        q_sub = q_c[qs:qe]
                        _fused_qsa_index_score_kernel[(triton.cdiv(tq, 64), triton.cdiv(width, 64))](
                            q_sub,
                            kd,
                            vis,
                            sc,
                            q_sub.stride(0),
                            q_sub.stride(1),
                            kd.stride(0),
                            sc.stride(0),
                            tq,
                            width,
                            inv_scale,
                            HEADS=heads,
                            D=dim,
                            BQ=64,
                            BK=64,
                            MODE=mode,
                            num_warps=4,
                            num_stages=3,
                        )
                        if stable_topk and (width - 1).bit_length() <= 30:
                            keys_i64 = torch.empty_like(sc, dtype=torch.int64)
                            n_elem = sc.numel()
                            shift = (width - 1).bit_length()
                            _qsa_stable_topk_keys_kernel[(triton.cdiv(n_elem, 1024), )](
                                sc, keys_i64, width, n_elem, shift, BLOCK=1024)
                            sel = keys_i64.topk(local_k, dim=-1, sorted=False).indices
                            del keys_i64
                        elif stable_topk:
                            sel = _stable_topk_indices(sc, local_k)
                        else:
                            sel = sc.topk(local_k, dim=-1, largest=True, sorted=False).indices
                        del sc
                    valid_sel = sel < vis[:, None]
                    if compact:
                        local_end = local_start + tq
                        ids = sel.to(torch.int32).masked_fill(~valid_sel, -1)
                        top_blocks[local_start:local_end, :local_k] = ids
                        local_start = local_end
                    else:
                        top_blocks[qs:qe, :local_k] = sel.long() + block_start
                        keep[qs:qe, :local_k] = valid_sel
            if compact and local_start != doc_end // cp_size:
                raise RuntimeError('Incomplete compact QSA query rows')
        block_start = block_end
    return top_blocks, keep


@torch.no_grad()
def _score_packed_blocks(q, block_keys, cu_seqlens, compress_ratio, block_topk, *, cp_size=1, cp_rank=0, compact=False):
    """Score each packed document against its own complete blocks.

    Return pack-space block IDs with the same padded width as global scoring.
    Invalid entries are identified by ``keep``, including documents without a
    complete block. Stable sorting retains the earlier block on score ties.
    Zigzag CP keeps the original GEMM tiles for numerical parity, skips tiles
    with no local queries and sorts only the rows consumed by this rank.
    Compact output stores document-relative int32 IDs in local query order
    with -1 for masked slots. The consumer reconstructs the causal tail.
    """
    fast_fn = globals().get('_score_packed_blocks_triton')
    if fast_fn is not None and q.is_cuda and block_keys.is_cuda:
        res = fast_fn(
            q,
            block_keys,
            cu_seqlens,
            compress_ratio,
            block_topk,
            cp_size=cp_size,
            cp_rank=cp_rank,
            compact=compact,
        )
        if res is not None:
            return res
    if not 0 <= cp_rank < cp_size:
        raise ValueError(f'Invalid context parallel rank {cp_rank} for size {cp_size}')
    total, heads, dim = q.shape
    k = min(block_topk, block_keys.shape[0])
    if compact:
        top_blocks = torch.full((total // cp_size, k), -1, dtype=torch.int32, device=q.device)
        keep = None
    else:
        top_blocks = torch.zeros(total, k, dtype=torch.long, device=q.device)
        keep = torch.zeros(total, k, dtype=torch.bool, device=q.device)
    boundaries = cu_seqlens.tolist()
    block_start = 0
    scale = math.sqrt(dim)
    for doc_start, doc_end in zip(boundaries, boundaries[1:]):
        if compact and (doc_end - doc_start) % (2 * cp_size):
            raise ValueError('Packed QSA requires padded zigzag document lengths')
        local_start = doc_start // cp_size
        blocks = (doc_end - doc_start) // compress_ratio
        block_end = block_start + blocks
        if blocks and k:
            local_k = min(k, blocks)
            keys = block_keys[block_start:block_end].float()
            block_ids = torch.arange(blocks, device=q.device)
            chunk = max(1, _QSA_INDEX_SCORE_CHUNK_BYTES // (heads * blocks * 4))
            ranges = _packed_query_ranges(doc_start, doc_end, cp_size, cp_rank)
            for start in range(doc_start, doc_end, chunk):
                end = min(start + chunk, doc_end)
                spans = [(max(start, left), min(end, right)) for left, right in ranges if left < end and right > start]
                if not spans:
                    continue
                scores = torch.einsum('thd,kd->thk', q[start:end].float(), keys)
                scores = torch.relu(scores).sum(dim=1) / scale
                for left, right in spans:
                    width = max(local_k, (right - doc_start) // compress_ratio)
                    local = scores[left - start:right - start, :width]
                    visible = (torch.arange(left, right, device=q.device) - doc_start + 1) // compress_ratio
                    valid = block_ids[None, :width] < visible[:, None]
                    local.masked_fill_(~valid, float('-inf'))
                    selected = _stable_topk_indices(local, local_k)
                    if compact:
                        local_end = local_start + (right - left)
                        ids = selected.masked_fill(~valid.gather(1, selected), -1)
                        top_blocks[local_start:local_end, :local_k] = ids
                        local_start = local_end
                        del ids
                    else:
                        top_blocks[left:right, :local_k] = selected + block_start
                        keep[left:right, :local_k] = valid.gather(1, selected)
                    del local, selected, valid
                del scores
            if compact and local_start != doc_end // cp_size:
                raise RuntimeError('Incomplete compact QSA query rows')
        block_start = block_end
    return top_blocks, keep


class QSAIndexer(nn.Module):
    """QSA block selection: score compressed key blocks, keep the top-k per query.

    ``_score_and_topk_blocks`` is shared by ``selection_as_mask`` ([b,1,s,s] bool) and
    ``selection_as_token_indices`` ([b,s,K] int64) so both encodings select the same key set.
    ``select_token_indices_thd`` is a separate thd implementation (per-document causal prefix;
    TE rejects arbitrary masks under thd). Dispatch: sbhd+CP==1 -> mask; thd or CP>1 -> indices.
    """

    def __init__(self, config, tp_group=None):
        super().__init__()
        self.config = config
        self.optimize_cp = getattr(config, 'context_parallel_size', 1) > 1 and get_env_args(
            'QSA_CP_OPTIMIZED', bool, False)
        self.tp_group = tp_group
        self.index_n_heads = config.indexer_n_heads
        self.index_kv_heads = config.indexer_kv_heads
        self.index_head_dim = config.indexer_head_dim
        self.compress_ratio = config.indexer_compress_ratio
        self.token_budget = config.indexer_budget
        self.block_topk = self.token_budget // self.compress_ratio
        self.index_qk_proj = TELinear(
            input_size=config.hidden_size,
            output_size=(self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            parallel_mode='duplicated',
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=True,
            skip_weight_param_allocation=False,
        )
        self.q_layernorm = Qwen4ExpTextRMSNorm(
            self.index_head_dim,
            eps=config.layernorm_epsilon,
            dtype=config.params_dtype,
            sequence_parallel=config.sequence_parallel)
        self.k_layernorm = Qwen4ExpTextRMSNorm(
            self.index_head_dim,
            eps=config.layernorm_epsilon,
            dtype=config.params_dtype,
            sequence_parallel=config.sequence_parallel)
        self.index_qk_proj.weight.sequence_parallel = config.sequence_parallel
        # QSA selection is non-differentiable and always runs without autograd.
        # Keep its pretrained parameters out of optimizer groups and DDP buckets.
        self.requires_grad_(False)

    def forward(self, *args, **kwargs):
        raise RuntimeError('QSAIndexer selects via selection_as_mask / selection_as_token_indices / '
                           'select_token_indices_thd, not forward.')

    @torch.no_grad()
    def _score_and_topk_blocks(self, hidden_states: torch.Tensor, freqs: torch.Tensor):
        """The selection itself: score every (query, block) pair and keep the top-k.

        Shared by ``selection_as_mask`` / ``selection_as_token_indices`` so both
        encodings describe the same choice.

        Args:
            hidden_states: ``[s, b, h]`` (mcore layout), pre-attention input --
                the same tensor the reference indexer consumes.
            freqs: mcore rotary frequencies ``[s, freq_b, 1, rot_dim]``, where
                ``freq_b`` is 1 for ordinary RoPE or ``b`` for batch-dependent
                MRoPE. mcore stores angles rather than cos/sin, so they are
                materialized here the way ``_patch_apply_rotary_pos_emb`` does
                (``cos(freqs) * mscale``), keeping the indexer's RoPE identical
                to the attention's.

        Returns:
            ``None`` when selection is a no-op (the causal prefix never exceeds
            the budget), else ``(top_blocks, keep, n_blocks)`` where
            ``top_blocks``/``keep`` are ``[b, s, k]`` (``k =
            min(block_topk, max_blocks)``) and ``n_blocks`` is ``[s]``.
        """
        s, b, _ = hidden_states.shape
        R = self.compress_ratio
        max_blocks = s // R
        if max_blocks <= self.block_topk:
            return None

        device = hidden_states.device
        # ---- project to indexer q/k ----
        # [s, b, h] -> [s, b, (nh + nkv) * d]
        qk = self.index_qk_proj(hidden_states)[0]
        q, token_k = torch.split(
            qk, [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1)
        # -> [b, s, nh, d] / [b, s, d]
        q = q.view(s, b, self.index_n_heads, self.index_head_dim).permute(1, 0, 2, 3)
        raw_keys = token_k.view(s, b, self.index_kv_heads, self.index_head_dim).permute(1, 0, 2, 3).squeeze(2)
        q = self.q_layernorm(q)

        # materialize cos/sin from mcore freqs [s, freq_b, 1, rot]; mrope makes dim 1 the real
        # batch, kept so it broadcasts.
        mscale = self.config.attention_scaling
        cos, sin = _materialize_rope(freqs, s, q.dtype, mscale)
        rot = cos.shape[-1]

        def apply_rope(t, cos_, sin_):
            t_rope, t_pass = t[..., :rot], t[..., rot:]
            t_rope = (t_rope * cos_) + (_rotate_half(t_rope) * sin_)
            return torch.cat((t_rope, t_pass), dim=-1)

        # queries rotate at their own position: cos [bf, s, rot] -> [bf, s, 1, rot]
        q = apply_rope(q, cos.unsqueeze(2), sin.unsqueeze(2))

        # ---- pool every block once (shared across queries) ----
        usable = max_blocks * R
        key_groups = raw_keys[:, :usable].view(b, max_blocks, R, self.index_head_dim)
        pooled = key_groups.float().mean(dim=2).to(raw_keys.dtype)
        pooled = self.k_layernorm(pooled)
        # blocks rotate at their first token's position
        starts = torch.arange(max_blocks, device=device) * R
        block_keys = apply_rope(pooled, cos[:, starts], sin[:, starts])  # [b, nb, d]

        # Bound score workspace by queries, preserving all candidate blocks.
        chunk_size = max(1, min(s, _QSA_INDEX_SCORE_CHUNK_BYTES // max(1, b * self.index_n_heads * max_blocks * 4)))
        n_blocks = (torch.arange(s, device=device) + 1) // R
        block_ids = torch.arange(max_blocks, device=device)
        k = min(self.block_topk, max_blocks)
        top_blocks = torch.empty((b, s, k), dtype=torch.long, device=device)
        keep = torch.empty((b, s, k), dtype=torch.bool, device=device)
        keys_float = block_keys.float()
        for start in range(0, s, chunk_size):
            end = min(start + chunk_size, s)
            scores = torch.einsum('bqhd,bkd->bqhk', q[:, start:end].float(), keys_float)
            scores = torch.relu(scores).sum(dim=2) / math.sqrt(self.index_head_dim)
            scores = scores.masked_fill((block_ids[None, :] >= n_blocks[start:end, None])[None], float('-inf'))
            selected = _stable_topk_indices(scores, k)
            top_blocks[:, start:end] = selected
            keep[:, start:end] = selected < n_blocks[None, start:end, None]
            del scores, selected
        return top_blocks, keep, n_blocks

    @torch.no_grad()
    def selection_as_mask(self, hidden_states: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        """Encode the selection as a bool mask, or ``None`` when it is a no-op.

        Returns:
            ``[b, 1, s, s]`` bool mask where True marks a *masked-out* key (TE's
            ``arbitrary`` convention), or ``None`` if every visible key is
            selected -- in which case the caller keeps the plain causal path and
            pays nothing.

        Only the causal, unpacked layout is handled; callers must not invoke this
        for packed/THD or context-parallel inputs (see the guard in the layer).
        """
        core = self._score_and_topk_blocks(hidden_states, freqs)
        # when seq lengths less than budget
        if core is None:
            return None
        top_blocks, keep, n_blocks = core
        s, b, _ = hidden_states.shape
        R = self.compress_ratio
        device = hidden_states.device

        # ---- top-k blocks -> token mask ----
        tok = (top_blocks.unsqueeze(-1) * R + torch.arange(R, device=device)).flatten(-2)
        keep_tok = keep.unsqueeze(-1).expand(-1, -1, -1, R).flatten(-2)

        allowed = torch.zeros((b, s, s + 1), dtype=torch.bool, device=device)
        allowed.scatter_(-1, torch.where(keep_tok, tok, torch.full_like(tok, s)).long(), True)
        allowed = allowed[..., :s]
        # tail: visible tokens after the last complete block are always attended
        pos = torch.arange(s, device=device)
        tail = (pos[None, :] >= (n_blocks * R)[:, None]) & (pos[None, :] <= pos[:, None])
        allowed |= tail[None]
        # causal safety net: block expansion never crosses it, but keep the invariant explicit
        # so a future layout change fails loudly instead of attending to the future
        allowed &= (pos[None, :] <= pos[:, None])[None]
        return ~allowed.unsqueeze(1)  # True == masked out

    @torch.no_grad()
    def selection_as_token_indices(self, hidden_states: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        """Encode the selection as token indices for the sparse kernel.

        Returns:
            ``[b, s, K]`` int64 (``K = block_topk*R + R``) with ``-1`` marking
            unused slots, or ``None`` when selection is a no-op. Indices live in
            per-sample sequence space, matching ``qsa_sparse_attention``'s sbhd
            branch. Top-block tokens and the query's own partial-block tail are
            disjoint, so the kernel attends each selected key exactly once.

        Same layout constraints as ``selection_as_mask`` (causal, unpacked).
        """
        core = self._score_and_topk_blocks(hidden_states, freqs)
        if core is None:
            return None
        top_blocks, keep, n_blocks = core
        s, b, _ = hidden_states.shape
        R = self.compress_ratio
        device = hidden_states.device
        k = top_blocks.shape[-1]
        arange_r = torch.arange(R, device=device)

        # top-k blocks expanded to tokens: [b, s, k, R] -> [b, s, k*R]; dropped
        # (-inf) slots carry -1 so the kernel skips them.
        tok = top_blocks.unsqueeze(-1) * R + arange_r
        top_idx = tok.flatten(-2)
        top_keep = keep.unsqueeze(-1).expand(-1, -1, -1, R).reshape(b, s, k * R)
        top_idx = torch.where(top_keep, top_idx, top_idx.new_full((), -1))

        # tail: the query's own partial block, causally truncated: [b, s, R]
        pos = torch.arange(s, device=device)
        tail_idx = (n_blocks * R)[:, None] + arange_r[None, :]  # [s, R]
        tail_idx = torch.where(tail_idx <= pos[:, None], tail_idx, tail_idx.new_full((), -1))
        tail_idx = tail_idx[None].expand(b, s, R)

        return torch.cat([top_idx, tail_idx], dim=-1).to(torch.int64)

    @torch.no_grad()
    def select_token_indices_thd(self,
                                 hidden_tok: torch.Tensor,
                                 freqs: torch.Tensor,
                                 cu_seqlens: torch.Tensor,
                                 force_materialize: bool = False,
                                 *,
                                 projected: bool = False,
                                 compact: bool = False,
                                 cp_size: int = 1,
                                 cp_rank: int = 0) -> torch.Tensor:
        """QSA selection for packed (thd) inputs, indices in pack space. Standalone: the causal
        prefix is per-document (from ``cu_seqlens``) and the batch dim is flattened into ``T``.

        Args:
            hidden_tok: ``[T, h]`` packed tokens or concatenated raw Q/K when already projected.
            projected: The caller ran the frozen token-wise projection before gathering CP shards.
            compact: Return local int32 block IDs for the packed CP attention kernel.
            freqs: rotary angles ``[T, ...]``; each row already encodes that token's
                in-document position, so they are reused as-is.
            cu_seqlens: ``[D+1]`` int document boundaries (``cu[0] == 0``, ``cu[-1] == T``).
            cp_size: Zigzag context parallel group size. Above one, only local query rows are valid.
            cp_rank: Rank within the zigzag group. The output retains global row and key numbering.

        Returns:
            ``[T, K]`` int64 pack-space indices (``K = block_topk*R + R``), ``-1`` unused; every
            index stays inside its query's document and causal prefix. ``None`` when selection
            is a no-op for every document, unless ``force_materialize`` is set (thd under CP,
            where TE's packed fallback has no usable backend on sm100).
        """
        T, _ = hidden_tok.shape
        R = self.compress_ratio
        device = hidden_tok.device
        doc_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).long()  # [D]
        D = doc_lens.numel()
        full_blocks = doc_lens // R  # complete R-blocks per document
        if not force_materialize and int(full_blocks.max().item()) <= self.block_topk:
            return None

        # ---- per-token document id / in-doc position ----
        token_doc = torch.repeat_interleave(torch.arange(D, device=device), doc_lens)  # [T]
        pos_in_doc = torch.arange(T, device=device) - cu_seqlens[token_doc].long()  # [T]

        # ---- project to indexer q/k ----
        qk = hidden_tok if projected else self.index_qk_proj(hidden_tok)[0]
        q, token_k = torch.split(
            qk, [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1)
        q = q.view(T, self.index_n_heads, self.index_head_dim)
        raw_keys = token_k.view(T, self.index_kv_heads, self.index_head_dim).squeeze(1)  # [T, d]
        q = self.q_layernorm(q)

        # rope on q at its in-doc position; not _materialize_rope: thd has no batch dim,
        # so trailing dims fold into rot here.
        mscale = self.config.attention_scaling
        f = freqs.reshape(freqs.shape[0], -1)[:T]
        cos = (torch.cos(f) * mscale).to(q.dtype)
        sin = (torch.sin(f) * mscale).to(q.dtype)
        rot = cos.shape[-1]

        def apply_rope(t, cos_, sin_):
            t_rope, t_pass = t[..., :rot], t[..., rot:]
            t_rope = (t_rope * cos_) + (_rotate_half(t_rope) * sin_)
            return torch.cat((t_rope, t_pass), dim=-1)

        q = apply_rope(q, cos.unsqueeze(1), sin.unsqueeze(1))  # [T, nh, d]

        # ---- pool complete blocks in pack space (shared across queries) ----
        NB = int(full_blocks.sum().item())
        token_in_full = pos_in_doc < (full_blocks * R)[token_doc]  # [T]
        block_in_doc = pos_in_doc // R  # [T]
        block_offset = torch.cumsum(full_blocks, 0) - full_blocks  # exclusive [D]
        global_block = block_offset[token_doc] + block_in_doc  # [T]

        pooled_sum = torch.zeros(NB, self.index_head_dim, device=device, dtype=torch.float32)
        gb = global_block[token_in_full]
        pooled_sum.index_add_(0, gb, raw_keys[token_in_full].float())
        pooled = (pooled_sum / R).to(raw_keys.dtype)  # exactly R tokens per full block
        pooled = self.k_layernorm(pooled)  # [NB, d]

        # blocks rotate at their first token's in-doc position
        block_doc = torch.repeat_interleave(torch.arange(D, device=device), full_blocks)  # [NB]
        block_in_doc_idx = torch.arange(NB, device=device) - block_offset[block_doc]  # [NB]
        first_pack = cu_seqlens[block_doc].long() + block_in_doc_idx * R  # [NB]
        block_keys = apply_rope(pooled, cos[first_pack], sin[first_pack])  # [NB, d]

        # ---- score only in-document blocks, chunked over queries ----
        top_blocks, keep = _score_packed_blocks(
            q, block_keys, cu_seqlens, R, self.block_topk, cp_size=cp_size, cp_rank=cp_rank, compact=compact)
        if compact:
            return top_blocks
        k = top_blocks.shape[1]

        # ---- top-k blocks -> token indices ----
        arange_r = torch.arange(R, device=device)
        base = cu_seqlens[block_doc[top_blocks]].long() + block_in_doc_idx[top_blocks] * R  # [T, k]
        top_idx = (base.unsqueeze(-1) + arange_r).flatten(-2)  # [T, k*R]
        top_keep = keep.unsqueeze(-1).expand(-1, -1, R).reshape(T, k * R)
        top_idx = torch.where(top_keep, top_idx, top_idx.new_full((), -1))

        # ---- tail: the query's own partial block, causally truncated ----
        q_nblocks = (pos_in_doc + 1) // R  # [T]
        tail_base = cu_seqlens[token_doc].long() + q_nblocks * R  # [T]
        tail_idx = tail_base.unsqueeze(-1) + arange_r[None, :]  # [T, R]
        token_pos = torch.arange(T, device=device)
        tail_idx = torch.where(tail_idx <= token_pos[:, None], tail_idx, tail_idx.new_full((), -1))

        return torch.cat([top_idx, tail_idx], dim=-1).to(torch.int64)
