# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformer_engine
from contextlib import nullcontext
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.gated_delta_net import GatedDeltaNet as _GatedDeltaNet
from megatron.core.ssm.gated_delta_net import GatedDeltaNetSubmodules, torch_chunk_gated_delta_rule
from megatron.core.tensor_parallel.mappings import (gather_from_sequence_parallel_region,
                                                    scatter_to_sequence_parallel_region)
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint, sharded_state_dict_default
from megatron.core.utils import deprecate_inference_params, nvtx_range_pop, nvtx_range_push
from typing import List, Optional

from mcore_bridge.config import ModelConfig
from mcore_bridge.model.modules.kernels.gdn_kernels import (
    gdn_gated_norm_repack,
    gdn_post_conv_prep,
    gdn_unzigzag_split,
    get_or_build_gdn_packed_meta,
    use_gdn_fused_pipeline,
)

try:
    from causal_conv1d import causal_conv1d_fn as _cuda_causal_conv1d_fn
except ImportError:
    _cuda_causal_conv1d_fn = None

try:
    from fla.modules.convolution import causal_conv1d
    from fla.modules.l2norm import l2norm
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
except ImportError:
    causal_conv1d = None
    l2norm = None
    chunk_gated_delta_rule = None

_CHUNK_GDR_SUPPORTS_CU_SEQLENS_CPU = (
    chunk_gated_delta_rule is not None
    and 'cu_seqlens_cpu' in inspect.signature(chunk_gated_delta_rule).parameters
)


# Code borrowed from NVIDIA/Megatron-LM
def _unpack_sequence(x, cu_seqlens, dim=1):
    unpacked_x = []
    num_seqs = cu_seqlens.shape[0] - 1
    for i in range(num_seqs):
        idx_start = cu_seqlens[i].item()
        idx_end = cu_seqlens[i + 1].item()
        chunked_index = [slice(None)] * dim + [slice(idx_start, idx_end)]
        unpacked_x.append(x[tuple(chunked_index)])
    return unpacked_x


# Code borrowed from NVIDIA/Megatron-LM
# Avoid the warning caused by `param[slices]`
def get_parameter_local_cp(
    param: torch.Tensor,
    dim: int,
    cp_group: torch.distributed.ProcessGroup,
    split_sections: Optional[List[int]] = None,
) -> torch.Tensor:
    """Get the local parameter for the current context parallel rank.

    Args:
        param (torch.Tensor): The entire parameter to get the local parameter for.
        dim (int): The dimension to split the parameter along. Usually the dimension of head.
        cp_group (torch.distributed.ProcessGroup): The context parallel group.
        split_sections (Optional[List[int]]): If not None,
            first split the parameter along the dimension dim into sections,
            then get the local hidden parallel weights separately,
            finally concatenate the local hidden parallel weights along the dimension dim.

    Returns:
        torch.Tensor: The local parameter for the current context parallel rank.
    """

    cp_size = cp_group.size()
    cp_rank = cp_group.rank()

    # No need to split if CP size is 1.
    if cp_size == 1:
        return param

    # Split first if needed.
    if split_sections is not None:
        inputs = torch.split(param, split_sections, dim=dim)
        outputs = []
        for p in inputs:
            p = get_parameter_local_cp(p, dim, cp_group)
            outputs.append(p)
        return torch.cat(outputs, dim=dim)

    # Slice the parameter.
    slices = [slice(None)] * param.dim()
    dim_size = param.size(dim=dim)
    slices[dim] = slice(cp_rank * dim_size // cp_size, (cp_rank + 1) * dim_size // cp_size)
    param = param[tuple(slices)]
    return param


# These see the gathered sequence, so their gradient is complete on every TP rank. `out_norm` is
# excluded: its weight is shared by all heads while the head axis is TP-split, so it needs the sum.
_FULL_SEQUENCE_PROJECTIONS = ('in_proj', 'in_proj_qkvz', 'in_proj_ba', 'out_proj')


def _force_sequence_parallel_off(root: nn.Module) -> None:
    for name in _FULL_SEQUENCE_PROJECTIONS:
        module = getattr(root, name, None)
        if module is None:
            continue
        for sub in module.modules():
            if hasattr(sub, 'sequence_parallel'):
                sub.sequence_parallel = False
            for param in sub.parameters(recurse=False):
                if hasattr(param, 'sequence_parallel'):
                    param.sequence_parallel = False


class GatedDeltaNet(_GatedDeltaNet):

    def __init__(self, config: ModelConfig, submodules: 'GatedDeltaNetSubmodules', *args, **kwargs):
        if config.linear_decoupled_in_proj:
            in_proj = submodules.in_proj
            submodules.in_proj = IdentityOp
        if 'cp_comm_type' not in inspect.signature(_GatedDeltaNet).parameters:
            kwargs.pop('cp_comm_type', None)
        try:
            super().__init__(config, submodules, *args, **kwargs)
        finally:
            if config.linear_decoupled_in_proj:
                submodules.in_proj = in_proj
        if not config.linear_decoupled_in_proj:
            return
        self.in_proj_qkvz_dim = self.qk_dim * 2 + self.v_dim * 2
        self.in_proj_ba_dim = self.num_value_heads * 2
        del self.in_proj
        self.in_proj_qkvz = build_module(
            submodules.in_proj,
            self.hidden_size,
            self.in_proj_qkvz_dim,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=self.bias,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='fc1',
            tp_group=self.pg_collection.tp,
        )
        if config.fp8_param:
            fp8_context = transformer_engine.pytorch.fp8_model_init(enabled=False)
        else:
            fp8_context = nullcontext()
        with fp8_context:
            self.in_proj_ba = build_module(
                submodules.in_proj,
                self.hidden_size,
                self.in_proj_ba_dim,
                config=self.config,
                init_method=self.config.init_method,
                gather_output=False,
                bias=self.bias,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name='fc1_ba',
                tp_group=self.pg_collection.tp,
            )

    @staticmethod
    def _resolve_cu_seqlens(cu_seqlens_padded, cu_seqlens_actual, total_seq_len, cp_size: int = 1):
        cu_seqlens = cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens_actual
        if cu_seqlens is None:
            return None
        cu_seqlens = cu_seqlens.reshape(-1)
        if cu_seqlens.numel() > 0 and cu_seqlens[0] != 0:
            total_cu = cu_seqlens[-1]
            if total_cu == total_seq_len:
                cu_seqlens = torch.cat([
                    torch.zeros(1, dtype=cu_seqlens.dtype, device=cu_seqlens.device),
                    cu_seqlens,
                ])
            elif total_cu - cu_seqlens[0] == total_seq_len:
                cu_seqlens = cu_seqlens - cu_seqlens[0]
        seq_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        if not (cu_seqlens[-1].eq(total_seq_len) & (seq_lengths % cp_size).eq(0).all()):
            return None
        return cu_seqlens

    def _can_use_native_sp_projections(self) -> bool:
        """Return True when in_proj/out_proj can stay natively sequence-parallel (AG/RS) without
        corrupting any non-TP-sharded parameters (such as fused LayerNorm weights or biases)."""
        if os.environ.get('MCORE_BRIDGE_GDN_NATIVE_SP', '1').strip().lower() in ('0', 'false', 'no', 'off'):
            return False
        if self.config.linear_decoupled_in_proj or self.bias:
            return False
        in_proj = getattr(self, 'in_proj', None)
        out_proj = getattr(self, 'out_proj', None)
        if in_proj is None or out_proj is None:
            return False
        if not (getattr(in_proj, 'sequence_parallel', False) and getattr(out_proj, 'sequence_parallel', False)):
            return False
        for mod in (in_proj, out_proj):
            for p in mod.parameters():
                if getattr(p, 'sequence_parallel', False):
                    return False
        return True

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        key_value_states: Optional[torch.Tensor] = None,
        inference_context: Optional[BaseInferenceContext] = None,
        attention_bias: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[int] = None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        **kwargs,
    ):
        """
        Perform a forward pass through the GDN module.

        Args:
            hidden_states (Tensor): Hidden states.
            attention_mask (Tensor): Attention mask.
            key_value_states (Optional[Tensor]): Key/value states (for cross attention).
            inference_context (Optional[BaseInferenceContext]): Inference context that manages
                KV cache.
            attention_bias (Optional[Tensor]): Attention bias.
            packed_seq_params (Optional[PackedSeqparams]): Parameters used for THD format.
            sequence_len_offset (Optional[int]): Sequence length offset used for
                inference CUDA graphs.

        Return:
            (Tuple[Tensor, Tensor]) GDN output and bias.

        """
        # TODO: Deal with attention_mask (There is an issue when left padding is used.)
        inference_context = deprecate_inference_params(inference_context, inference_params)

        use_sp = self.config.sequence_parallel and self.tp_size > 1
        tp_group = self.pg_collection.tp
        cp_size = self.config.context_parallel_size
        fused_pipeline = (
            use_gdn_fused_pipeline()
            and not self.config.deterministic_mode
            and hidden_states.is_cuda
            and chunk_gated_delta_rule is not None
        )
        use_native_sp = bool(use_sp and fused_pipeline and self._can_use_native_sp_projections())
        if use_sp and not use_native_sp:
            # Everything below runs on the full sequence; switch sequence_parallel off so the
            # gradients are not summed again over the tensor parallel group.
            _force_sequence_parallel_off(self)
            hidden_states = gather_from_sequence_parallel_region(
                hidden_states,
                tensor_parallel_output_grad=False,
                group=tp_group,
            )

        seq_len, batch, _ = hidden_states.shape
        if use_native_sp:
            seq_len = seq_len * self.tp_size * cp_size
        elif use_sp:
            seq_len = seq_len * cp_size
        else:
            seq_len = seq_len * self.sp_size * cp_size

        if inference_context is not None:
            assert (
                inference_context.is_static_batching()), 'GDN does not currently support dynamic inference batching.'
            assert not self.config.sequence_parallel
            # TODO: support inference
            raise NotImplementedError('GDN does not support inference for now.')

        cu_seqlens = None
        cu_seqlens_cpu = None
        packed_meta = None
        if packed_seq_params is not None:
            total_seq_len = seq_len
            if fused_pipeline:
                packed_meta = get_or_build_gdn_packed_meta(
                    packed_seq_params, total_seq_len=total_seq_len, cp_size=cp_size
                )
                if packed_meta is not None:
                    cu_seqlens = packed_meta.cu_seqlens
                    cu_seqlens_cpu = packed_meta.cu_seqlens_cpu
                else:
                    cu_seqlens = packed_seq_params.cu_seqlens_q
            else:
                cu_seqlens = self._resolve_cu_seqlens(
                    getattr(packed_seq_params, 'cu_seqlens_q_padded', None),
                    packed_seq_params.cu_seqlens_q,
                    total_seq_len,
                    cp_size=cp_size,
                )
                if cu_seqlens is None:
                    cu_seqlens = packed_seq_params.cu_seqlens_q

        # Input projection
        num_key_heads_per_device = self.num_key_heads // self.tp_size // cp_size
        num_value_heads_per_device = self.num_value_heads // self.tp_size // cp_size
        nvtx_range_push(suffix='in_proj')
        if self.config.linear_decoupled_in_proj:
            qkvz, _ = self.in_proj_qkvz(hidden_states)
            if self.config.fp8_param:
                fp8_context = transformer_engine.pytorch.fp8_autocast(enabled=False)
            else:
                fp8_context = nullcontext()
            with fp8_context:
                ba, _ = self.in_proj_ba(hidden_states)
            # Use num_key_heads // tp_size (not further divided by cp_size) because
            # the linear outputs are only TP-split at this point; CP a2a happens later.
            num_key_heads_per_tp = self.num_key_heads // self.tp_size
            qkvz = qkvz.view(qkvz.shape[:-1] + (num_key_heads_per_tp, qkvz.shape[-1] // num_key_heads_per_tp))
            ba = ba.view(ba.shape[:-1] + (num_key_heads_per_tp, ba.shape[-1] // num_key_heads_per_tp))
            qkvzba = torch.concat([qkvz, ba], dim=-1).view(*qkvz.shape[:2], -1)
        else:
            qkvzba, _ = self.in_proj(hidden_states)
        nvtx_range_pop(suffix='in_proj')

        use_packed_cp_a2a = bool(
            fused_pipeline
            and cp_size > 1
            and batch == 1
            and packed_meta is not None
            and packed_meta.can_packed_cp_a2a
        )
        perm_idx = packed_meta.thd_perm_idx if use_packed_cp_a2a else None
        perm_inv = packed_meta.thd_perm_inv if use_packed_cp_a2a else None

        if cp_size > 1:
            from megatron.core.ssm.gated_delta_net import tensor_a2a_cp2hp, tensor_a2a_hp2cp
            if use_packed_cp_a2a:
                qkvzba = tensor_a2a_cp2hp(
                    qkvzba,
                    seq_dim=0,
                    head_dim=-1,
                    cp_group=self.pg_collection.cp,
                    undo_attention_load_balancing=False,
                )
            elif cu_seqlens is not None:
                unpacked_qkvzba = _unpack_sequence(qkvzba, cu_seqlens // self.cp_size, dim=0)
                outputs = []
                for qkvzba_i in unpacked_qkvzba:
                    qkvzba_i = tensor_a2a_cp2hp(
                        qkvzba_i,
                        seq_dim=0,
                        head_dim=-1,
                        cp_group=self.pg_collection.cp,
                    )
                    outputs.append(qkvzba_i)
                qkvzba = torch.cat(outputs, dim=0)
            else:
                # CP All to All: CP to HP
                qkvzba = tensor_a2a_cp2hp(
                    qkvzba,
                    seq_dim=0,
                    head_dim=-1,
                    cp_group=self.pg_collection.cp,
                )

        # Transpose (s, b, x -> b, s, x) + optional THD un-zigzag + split (qkv, gate, beta, alpha)
        d_qkv = (self.qk_dim * 2 + self.v_dim) // self.num_key_heads
        d_z = self.v_dim // self.num_key_heads
        d_ba = self.num_value_heads // self.num_key_heads
        if fused_pipeline:
            qkv, gate, beta, alpha = gdn_unzigzag_split(
                qkvzba,
                perm_idx=perm_idx,
                perm_inv=perm_inv,
                num_k_heads=num_key_heads_per_device,
                d_qkv=d_qkv,
                d_z=d_z,
                d_ba=d_ba,
                value_head_dim=self.value_head_dim,
            )
        else:
            qkvzba = qkvzba.view(qkvzba.shape[:-1]
                                 + (num_key_heads_per_device, qkvzba.shape[-1] // num_key_heads_per_device))
            qkvzba = qkvzba.transpose(0, 1)
            qkv, gate, beta, alpha = torch.split(qkvzba, [d_qkv, d_z, d_ba, d_ba], dim=-1)
            gate = gate.reshape(batch, seq_len, -1, self.value_head_dim)
            beta = beta.reshape(batch, seq_len, -1)
            alpha = alpha.reshape(batch, seq_len, -1)
            qkv = qkv.reshape(batch, seq_len, -1)

        # Convolution on qkv
        nvtx_range_push(suffix='conv1d')
        if cp_size > 1:
            conv1d_weight = get_parameter_local_cp(
                self.conv1d.weight,
                dim=0,
                cp_group=self.pg_collection.cp,
            )
            conv1d_bias = (
                get_parameter_local_cp(
                    self.conv1d.bias,
                    dim=0,
                    cp_group=self.pg_collection.cp,
                ) if self.conv_bias else None)
        else:
            conv1d_weight = self.conv1d.weight
            conv1d_bias = self.conv1d.bias

        if (causal_conv1d is None and _cuda_causal_conv1d_fn is None) or self.config.deterministic_mode:
            assert cu_seqlens is None, 'Packed sequences are not supported when fla is not available.'
            qkv = qkv.transpose(1, 2).contiguous()  # b, s, d -> b, d, s
            conv_out = F.conv1d(
                input=qkv,
                weight=conv1d_weight,
                bias=conv1d_bias,
                stride=self.conv1d.stride,
                padding=self.conv1d.padding,
                dilation=self.conv1d.dilation,
                groups=self.conv_dim // self.tp_size // cp_size,
            )
            qkv = self.act_fn(conv_out[..., :seq_len])
            qkv = qkv.transpose(1, 2)  # b, d, s -> b, s, d
        elif (
            fused_pipeline
            and _cuda_causal_conv1d_fn is not None
            and self.activation in ('silu', 'swish')
            and (cu_seqlens is None or (packed_meta is not None and batch == 1))
        ):
            # Native CUDA causal_conv1d_fn: zero Triton autotune/recompilation across variable T.
            seq_idx = packed_meta.seq_idx if packed_meta is not None else None
            qkv = _cuda_causal_conv1d_fn(
                x=qkv.transpose(1, 2),
                weight=conv1d_weight.squeeze(1),
                bias=conv1d_bias,
                seq_idx=seq_idx,
                activation=self.activation,
            ).transpose(1, 2)
        else:
            assert self.activation in ['silu', 'swish']
            qkv = causal_conv1d(
                x=qkv,
                weight=conv1d_weight.squeeze(1),  # d, 1, w -> d, w
                bias=conv1d_bias,
                activation=self.activation,
                cu_seqlens=cu_seqlens,
            )[0]
        nvtx_range_pop(suffix='conv1d')

        # Prepare q, k, v, g, beta
        if cp_size > 1:
            A_log_local_cp = get_parameter_local_cp(self.A_log, dim=0, cp_group=self.pg_collection.cp)
            dt_bias_local_cp = get_parameter_local_cp(self.dt_bias, dim=0, cp_group=self.pg_collection.cp)
        else:
            A_log_local_cp, dt_bias_local_cp = self.A_log, self.dt_bias

        if fused_pipeline:
            nvtx_range_push(suffix='g_and_beta')
            query, key, value, g, beta = gdn_post_conv_prep(
                qkv=qkv,
                alpha=alpha,
                beta=beta,
                A_log=A_log_local_cp,
                dt_bias=dt_bias_local_cp,
                num_k_heads=num_key_heads_per_device,
                num_v_heads=num_value_heads_per_device,
                dk=self.key_head_dim,
                dv=self.value_head_dim,
                use_qk_l2norm=self.use_qk_l2norm,
            )
            nvtx_range_pop(suffix='g_and_beta')
        else:
            # Split qkv into query, key, and value
            qkv = qkv.view(qkv.shape[:-1] + (num_key_heads_per_device, qkv.shape[-1] // num_key_heads_per_device))
            query, key, value = torch.split(
                qkv,
                [self.qk_dim // self.num_key_heads, self.qk_dim // self.num_key_heads, self.v_dim // self.num_key_heads],
                dim=-1,
            )
            query = query.reshape(batch, seq_len, -1, self.key_head_dim)
            key = key.reshape(batch, seq_len, -1, self.key_head_dim)
            value = value.reshape(batch, seq_len, -1, self.value_head_dim)
            # Apply L2 norm to query and key
            if self.use_qk_l2norm:
                query = l2norm(query.contiguous())
                key = l2norm(key.contiguous())
            if self.num_value_heads // self.num_key_heads > 1:
                query = query.repeat_interleave(self.num_value_heads // self.num_key_heads, dim=2)
                key = key.repeat_interleave(self.num_value_heads // self.num_key_heads, dim=2)

            # Make contiguous
            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()
            gate = gate.contiguous()
            beta = beta.contiguous()
            alpha = alpha.contiguous()

            # Calculate g and beta
            nvtx_range_push(suffix='g_and_beta')
            g = -A_log_local_cp.exp() * F.softplus(alpha.float() + dt_bias_local_cp)  # In fp32
            beta = beta.sigmoid()
            nvtx_range_pop(suffix='g_and_beta')

        nvtx_range_push(suffix='gated_delta_rule')
        if self.config.deterministic_mode:
            assert cu_seqlens is None, ('cu_seqlens is not supported for torch_chunk_gated_delta_rule for now.')
            core_attn_out, last_recurrent_state = torch_chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=False,
            )
        else:
            gdr_kwargs = dict(
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=False,
                cu_seqlens=cu_seqlens,
            )
            if _CHUNK_GDR_SUPPORTS_CU_SEQLENS_CPU and cu_seqlens_cpu is not None:
                gdr_kwargs['cu_seqlens_cpu'] = cu_seqlens_cpu
            core_attn_out, last_recurrent_state = chunk_gated_delta_rule(
                query,
                key,
                value,
                **gdr_kwargs,
            )
        nvtx_range_pop(suffix='gated_delta_rule')

        # RMSNorm + (SiLU or Sigmoid) gate + transpose (+ optional THD repack for single hp2cp A2A)
        output_gate_type = getattr(self.config, 'output_gate_type', None)
        is_base_gated_norm = type(self)._apply_gated_norm is _GatedDeltaNet._apply_gated_norm
        is_known_output_gate = (
            type(self).__name__ == 'Qwen4ExpGDN'
            and output_gate_type in ('sigmoid', 'silu', 'swish', None)
        )
        use_sigmoid_gate = bool(not is_base_gated_norm and output_gate_type == 'sigmoid')
        can_fuse_norm = (
            fused_pipeline
            and (is_base_gated_norm or is_known_output_gate)
            and getattr(self.config, 'normalization', 'RMSNorm') == 'RMSNorm'
            and hasattr(self.out_norm, 'weight')
            and hasattr(self.out_norm, 'eps')
            and (use_sigmoid_gate or self.activation in ('silu', 'swish'))
        )
        nvtx_range_push(suffix='gated_norm')
        if can_fuse_norm:
            norm_out = gdn_gated_norm_repack(
                core_attn_out,
                gate,
                self.out_norm.weight,
                float(self.out_norm.eps),
                bool(getattr(self.out_norm, 'zero_centered_gamma', False)),
                use_sigmoid_gate=use_sigmoid_gate,
                perm_idx=perm_idx,
                perm_inv=perm_inv,
            )
            nvtx_range_pop(suffix='gated_norm')
        else:
            norm_out = self._apply_gated_norm(core_attn_out, gate)
            nvtx_range_pop(suffix='gated_norm')
            # Transpose: b s x --> s b x
            norm_out = norm_out.reshape(batch, seq_len, -1)
            norm_out = norm_out.transpose(0, 1).contiguous()
            if use_packed_cp_a2a:
                norm_out = norm_out.index_select(0, perm_inv)

        if cp_size > 1:
            if use_packed_cp_a2a:
                norm_out = tensor_a2a_hp2cp(
                    norm_out,
                    seq_dim=0,
                    head_dim=-1,
                    cp_group=self.pg_collection.cp,
                    redo_attention_load_balancing=False,
                )
            elif cu_seqlens is not None:
                unpacked_norm_out = _unpack_sequence(norm_out, cu_seqlens, dim=0)
                outputs = []
                for norm_out_i in unpacked_norm_out:
                    norm_out_i = tensor_a2a_hp2cp(norm_out_i, seq_dim=0, head_dim=-1, cp_group=self.pg_collection.cp)
                    outputs.append(norm_out_i)
                norm_out = torch.cat(outputs, dim=0)
            else:
                norm_out = tensor_a2a_hp2cp(norm_out, seq_dim=0, head_dim=-1, cp_group=self.pg_collection.cp)

        # Output projection
        nvtx_range_push(suffix='out_proj')
        out, out_bias = self.out_proj(norm_out)
        nvtx_range_pop(suffix='out_proj')

        if use_sp and not use_native_sp:
            out = scatter_to_sequence_parallel_region(out, group=tp_group)

        return out, out_bias

    def sharded_state_dict(self, prefix='', sharded_offsets=(), metadata=None, tp_group=None):
        """Provide a sharded state dictionary for distributed checkpointing."""
        from megatron.core.transformer.utils import ensure_metadata_has_dp_cp_group

        # Guard for cases metadata is not provided
        metadata = ensure_metadata_has_dp_cp_group(metadata)

        sharded_state_dict = {}
        # Parameters
        self._save_to_state_dict(sharded_state_dict, '', keep_vars=True)
        sharded_state_dict = make_sharded_tensors_for_checkpoint(
            sharded_state_dict,
            prefix,
            tensor_parallel_layers_axis_map={
                'A_log': 0,
                'dt_bias': 0,
            },  # parameters sharded across TP
            sharded_offsets=sharded_offsets,
            tp_group=(tp_group if tp_group is not None else self.pg_collection.tp),
            dp_cp_group=metadata['dp_cp_group'],
        )
        # Submodules
        tp_group = tp_group if tp_group is not None else self.pg_collection.tp
        for name, module in self.named_children():
            if name == 'conv1d':
                # Add TP sharding for Conv1d
                module_sd = module.state_dict(prefix='', keep_vars=True)
                tp_sharding_map = {'weight': 0}
                if self.conv_bias:
                    tp_sharding_map['bias'] = 0
                module_sharded_sd = make_sharded_tensors_for_checkpoint(
                    module_sd,
                    f'{prefix}{name}.',
                    tp_sharding_map,
                    sharded_offsets,
                    tp_group=tp_group,
                    dp_cp_group=metadata['dp_cp_group'],
                )
            else:
                module_sharded_sd = sharded_state_dict_default(
                    module, f'{prefix}{name}.', sharded_offsets, metadata, tp_group=tp_group)

            sharded_state_dict.update(module_sharded_sd)

        return sharded_state_dict
