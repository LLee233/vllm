# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen3Next model."""

from collections.abc import Iterable
from itertools import islice
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from transformers.activations import ACT2FN

from vllm.attention import Attention, AttentionBackend, AttentionMetadata
from vllm.compilation.decorators import support_torch_compile
from vllm.config import (
    CacheConfig,
    ModelConfig,
    SpeculativeConfig,
    VllmConfig,
    get_current_vllm_config,
)
from vllm.distributed import (
    divide,
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fla.ops import (
    RMSNormGated,
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
)
from vllm.model_executor.layers.fused_moe import SharedFusedMoE
from vllm.model_executor.layers.layernorm import GemmaRMSNorm as Qwen3NextRMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_mixer2 import mamba_v2_sharded_weight_loader
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE,
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP as Qwen3NextMLP
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs import Qwen3NextConfig
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from .interfaces import (
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    SupportsLoRA,
    SupportsPP,
)
from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)

logger = init_logger(__name__)

KVCache = tuple[torch.Tensor, torch.Tensor]


class HPURMSNormGated(nn.Module):

    def __init__(
        self,
        hidden_size,
        eps: float = 1e-5,
        group_size: Optional[int] = None,
        norm_before_gate: bool = False,
        dtype: Optional[torch.dtype] = None,
    ):
        """
        If group_size is not None, we do GroupNorm with each group having
        group_size elements. group_size=None is equivalent to
        group_size=hidden_size (i.e. there's only 1 group).
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(hidden_size))
        self.register_parameter("bias", None)
        self.group_size = group_size
        self.norm_before_gate = norm_before_gate
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)

    def forward(self, hidden_states, gate=None):
        """
        If z is not None, we do norm(x) * silu(z)
        if norm_before_gate, else norm(x * silu(z))
        """
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        # Norm before gate
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * F.silu(gate.to(torch.float32))

        return hidden_states.to(input_dtype)


def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    eye_constant,
    chunk_size=64,
    initial_state=None,
    output_final_state=True,
    use_qk_l2norm_in_kernel=True,
):
    initial_dtype = query.dtype
    # print(f"initial_dtype in chunk rule: {initial_dtype}")
    if use_qk_l2norm_in_kernel:
        head_dim = query.size(-1)
        inv_scale = head_dim**-0.5
        query = F.rms_norm(query, (head_dim, ), eps=1e-6) * inv_scale
        key = F.rms_norm(key, (head_dim, ), eps=1e-6) * inv_scale
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32)
        for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size > 0:
        query = F.pad(query, (0, 0, 0, pad_size))
        key = F.pad(key, (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta = F.pad(beta, (0, pad_size))
        g = F.pad(g, (0, pad_size))
    tot_len = sequence_length + pad_size
    scale = 1 / (query.shape[-1]**0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size,
                                 chunk_size,
                                 dtype=torch.bool,
                                 device=query.device),
                      diagonal=0)

    # chunk decay
    g = g.cumsum(dim=-1)
    g_exp = g.exp()
    decay_mask = ((g.unsqueeze(-1) -
                   g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((torch.matmul(k_beta.contiguous(),
                           key.transpose(-1, -2).contiguous())) *
             decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].contiguous()
        sub = attn[..., :i, :]
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)[..., :i]
    attn = attn + eye_constant
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g_exp.unsqueeze(-1))
    last_recurrent_state = (torch.zeros(batch_size, num_heads, k_head_dim,
                                        v_head_dim).to(value) if initial_state
                            is None else initial_state.to(value))
    core_attn_out = torch.zeros_like(value)
    mask = torch.tril(torch.ones(chunk_size,
                                 chunk_size,
                                 dtype=torch.bool,
                                 device=query.device),
                      diagonal=0)
    mask = mask.view(1, 1, 1, chunk_size, chunk_size)
    attn = (query @ key.transpose(-1, -2)) * decay_mask * mask
    qg = query * g_exp[..., None]
    delta_g_exp = (g[:, :, :, -1, None] - g).exp()[..., None]
    k_term = (key * delta_g_exp)

    # for each chunk
    for i in range(0, tot_len // chunk_size):
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = value[:, :, i] - v_prime
        attn_inter = qg[:, :, i] @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn[:, :, i] @ v_new
        last_recurrent_state = (
            last_recurrent_state * g_exp[:, :, i, -1, None, None] +
            k_term[:, :, i].transpose(-1, -2) @ v_new)

    if not output_final_state:
        last_recurrent_state = None
    else:
        last_recurrent_state = last_recurrent_state.to(initial_dtype)
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0],
                                          core_attn_out.shape[1], -1,
                                          core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1,
                                            2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def torch_recurrent_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    recurrent_state,
    output_final_state=True,
    use_qk_l2norm_in_kernel=True,
):
    initial_dtype = query.dtype
    # print(f"initial_dtype in delta rule: {initial_dtype}")
    # print(f"shape in recurrent rule: {query.shape}, {key.shape}, {value.shape}, {g.shape}, {beta.shape}, {recurrent_state.shape}")
    if use_qk_l2norm_in_kernel:
        head_dim = query.size(-1)
        inv_scale = head_dim**-0.5
        query = F.rms_norm(query, (head_dim, ), eps=1e-6) * inv_scale
        key = F.rms_norm(key, (head_dim, ), eps=1e-6) * inv_scale
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32)
        for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1]**0.5)
    query = query * scale

    recurrent_state = recurrent_state.to(value)

    actual_token_nums = recurrent_state.shape[0]
    if sequence_length > 1 or actual_token_nums > 1:
        core_attn_out = torch.zeros(batch_size, num_heads, sequence_length,
                                    v_head_dim).to(value)
        # you sure it's head?
        for i in range(actual_token_nums):
            recurrent_state_i = recurrent_state[i:i+1, :, :, :]
            q_t = query[:, :, i]
            k_t = key[:, :, i]
            v_t = value[:, :, i]
            g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
            beta_t = beta[:, :, i].unsqueeze(-1)

            recurrent_state_i = recurrent_state_i * g_t
            kv_mem = (recurrent_state_i * k_t.unsqueeze(-1)).sum(dim=-2)
            delta = (v_t - kv_mem) * beta_t
            recurrent_state_i = recurrent_state_i + k_t.unsqueeze(
                -1) * delta.unsqueeze(-2)
            core_attn_out[:, :, i] = (recurrent_state_i *
                                      q_t.unsqueeze(-1)).sum(dim=-2)
            recurrent_state[i:i+1, :, :, :] = recurrent_state_i
    else:
        q_t = query.squeeze(-2)
        k_t = key.squeeze(-2)
        v_t = value.squeeze(-2)
        g_t = g.squeeze(-1).exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta

        recurrent_state = recurrent_state * g_t
        kv_mem = (recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        recurrent_state.add_(k_t.unsqueeze(-1) * delta.unsqueeze(-2))
        core_attn_out = (recurrent_state *
                         q_t.unsqueeze(-1)).sum(dim=-2).unsqueeze(-2)

    if not output_final_state:
        recurrent_state = None
    else:
        recurrent_state = recurrent_state.to(initial_dtype)
    core_attn_out = core_attn_out.transpose(1,
                                            2).contiguous().to(initial_dtype)
    return core_attn_out, recurrent_state

def torch_causal_conv1d_update(x: torch.Tensor,
                         conv_state: torch.Tensor,
                         weight: torch.Tensor,
                         bias: Optional[torch.Tensor] = None,
                         conv_state_indices: Optional[torch.Tensor] = None):
    """
    x: (batch, dim) or (batch, seq, dim)
    conv_state: (batch, state_len, dim), where state_len >= width - 1
    weight: (dim, 1, width)
    bias: (dim,)
    cache_seqlens: (batch,), dtype int32.
        If not None, the conv_state is treated as a circular buffer.
        The conv_state will be updated by copying x to the conv_state 
        starting at the index
        @cache_seqlens % state_len.
    conv_state_indices: (batch,), dtype int32
        If not None, the conv_state is a larger tensor along the batch dim, 
        and we are selecting the batch coords specified by conv_state_indices.
        Useful for a continuous batching scenario.
    pad_slot_id: int
            if cache_indices is passed, lets the kernel identify padded 
            entries that will not be processed, 
            for example: cache_indices = [pad_slot_id, 1 ,20 ,pad_slot_id] 
            in this case, the kernel will not process entries at 
            indices 0 and 3
    out: (batch, dim) or (batch, seq, dim)
    """
    initial_dtype = x.dtype
    x = x.reshape(1, -1, x.shape[-1])
    prev_conv_state = torch.index_select(conv_state,
                                         dim=0,
                                         index=conv_state_indices).transpose(1, 2)
    # [1, dim, state_len + seq_len]
    # print(f"x.shape in conv1d: {x.shape} {x.device}")
    # print(f"prev_conv_state.shape in conv1d: {prev_conv_state.shape} {prev_conv_state.device}")
    # print(f"weight.shape in conv1d: {weight.shape} {weight.device}")
    x_t = x.transpose(1, 2)
    decode_nums = conv_state_indices.shape[0]
    if x_t.shape[2] > 1 and decode_nums > 1:
        new_conv_state = torch.zeros((x_t.shape[2], x_t.shape[1], prev_conv_state.shape[2]+1), device=x_t.device, dtype=x_t.dtype)
        for i in range(conv_state_indices.shape[0]):
            # print(f"prev_conv_state[i, :, :] shape: {prev_conv_state[i, :, :].shape}")
            # print(f"x_t[:, :, i] shape: {x_t[:, :, i].shape}")
            temp = torch.concat([prev_conv_state[i:i+1, :, :], x_t[:, :, i:i+1]], dim=-1)
            new_conv_state[i:i+1, :, :] = temp
    else:
        new_conv_state = torch.concat([prev_conv_state, x_t], dim=-1)

    # weight = [width, dim]
    # 是因为state_len==width-1且seq_len==1才成立的。。。需要优化
    output = (new_conv_state * weight.transpose(0, 1).unsqueeze(0)).sum(dim=-1)
    if bias is not None:
        output.add_(bias)
    # TODO: activation function should be configurable
    output = F.silu(output).to(initial_dtype)

    return output, new_conv_state[:decode_nums, :, 1:].transpose(1, 2).to(initial_dtype)

class Qwen3NextSparseMoeBlock(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        parallel_config = vllm_config.parallel_config
        quant_config = vllm_config.quant_config

        self.tp_size = get_tensor_model_parallel_world_size()

        self.ep_group = get_ep_group().device_group
        self.ep_rank = self.ep_group.rank()
        self.ep_size = self.ep_group.size()
        self.n_routed_experts = config.num_experts

        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe

        if self.tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_experts}."
            )

        # Load balancing settings.
        vllm_config = get_current_vllm_config()
        eplb_config = vllm_config.parallel_config.eplb_config
        self.enable_eplb = parallel_config.enable_eplb

        self.n_logical_experts = self.n_routed_experts
        self.n_redundant_experts = eplb_config.num_redundant_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size

        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = (
            self.physical_expert_start + self.n_local_physical_experts
        )

        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate",
        )

        self.shared_expert_gate = torch.nn.Linear(config.hidden_size, 1, bias=False)

        if config.shared_expert_intermediate_size > 0:
            self.shared_expert = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.shared_expert_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                expert_gate=self.shared_expert_gate,
                prefix=f"{prefix}.shared_expert",
            )
        else:
            self.shared_expert = None

        self.experts = SharedFusedMoE(
            shared_experts=self.shared_expert,
            num_experts=self.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=False,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            is_sequence_parallel=self.is_sequence_parallel,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # NOTE: hidden_states can have either 1D or 2D shape.
        orig_shape = hidden_states.shape
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        if self.is_sequence_parallel:
            hidden_states = sequence_parallel_chunk(hidden_states)

        # router_logits: (num_tokens, n_experts)
        router_logits, _ = self.gate(hidden_states)
        final_hidden_states = self.experts(
            hidden_states=hidden_states, router_logits=router_logits
        )

        if self.shared_expert is not None:
            final_hidden_states = final_hidden_states[0] + final_hidden_states[1]

        if self.is_sequence_parallel:
            final_hidden_states = tensor_model_parallel_all_gather(
                final_hidden_states, 0
            )
            final_hidden_states = final_hidden_states[:num_tokens]
        elif self.tp_size > 1:
            final_hidden_states = self.experts.maybe_all_reduce_tensor_model_parallel(  # noqa E501
                final_hidden_states
            )

        return final_hidden_states.view(orig_shape)


class Qwen3NextGatedDeltaNet(nn.Module, MambaBase):
    @property
    def mamba_type(self) -> str:
        return "linear_attention"

    def get_attn_backend(self) -> type["AttentionBackend"]:
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend

        return GDNAttentionBackend

    def get_state_dtype(self) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            self.model_config.dtype, self.cache_config.mamba_cache_dtype
        )

    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            self.tp_size,
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            self.conv_kernel_size,
            self.num_spec,
        )

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: Qwen3NextConfig,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        speculative_config: SpeculativeConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = extract_layer_index(prefix)
        self.activation = config.hidden_act
        self.act = ACT2FN[config.hidden_act]
        self.layer_norm_epsilon = config.rms_norm_eps
        self.prefix = prefix

        self.config = config
        self.model_config = model_config
        self.cache_config = cache_config
        self.quant_config = quant_config
        self.speculative_config = speculative_config
        self.num_spec = (
            self.speculative_config.num_speculative_tokens
            if self.speculative_config
            else 0
        )

        # QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = ColumnParallelLinear(
            input_size=self.conv_kernel_size,
            output_size=self.conv_dim,
            bias=False,
            prefix=f"{prefix}.conv1d",
        )
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)
        self.conv1d_weight = None

        # projection of the input hidden states
        self.projection_size_qkvz = self.key_dim * 2 + self.value_dim * 2
        self.projection_size_ba = self.num_v_heads * 2
        self.in_proj_qkvz = ColumnParallelLinear(
            input_size=self.hidden_size,
            output_size=self.projection_size_qkvz,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.in_proj_qkvz",
        )
        # ba_proj doesn't support blockwise fp8 quantization.
        self.in_proj_ba = ColumnParallelLinear(
            input_size=self.hidden_size,
            output_size=self.projection_size_ba,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.in_proj_ba",
        )

        query_key_settings = (self.key_dim, 0, False)
        value_settings = (self.value_dim, 0, False)

        delattr(self.conv1d.weight, "weight_loader")
        set_weight_attrs(
            self.conv1d.weight,
            {
                "weight_loader": mamba_v2_sharded_weight_loader(
                    [
                        query_key_settings,
                        query_key_settings,
                        value_settings,
                    ],
                    self.tp_size,
                    self.tp_rank,
                )
            },
        )
        max_prefill_bs = vllm_config.scheduler_config.max_num_seqs
        max_decode_bs = vllm_config.scheduler_config.max_num_seqs
        mamba_cache_bs = max_decode_bs + max(8, max_decode_bs)
        
        if max_prefill_bs is not None:
            mamba_cache_bs += max_prefill_bs
        else:
            mamba_cache_bs += max_decode_bs
        
        conv_state_shape = (mamba_cache_bs, 
                            self.conv_kernel_size - 1,
                            divide(self.conv_dim, self.tp_size)
                            )
        temporal_state_shape = (mamba_cache_bs,
                                divide(self.num_v_heads, self.tp_size),
                                self.head_k_dim, self.head_v_dim)

        self.conv_state = torch.empty(conv_state_shape,
                                      dtype=config.dtype,
                                      device=self.conv1d.weight.device)
        self.ssm_state = torch.empty(temporal_state_shape,
                                     dtype=config.dtype,
                                     device=self.conv1d.weight.device)
        
        self.chunk_size = 64
        self.eye_constant = torch.eye(self.chunk_size,
                                      dtype=torch.float32,
                                      device=self.conv1d.weight.device)

        # selective projection used to make dt, B and C input dependant

        # time step projection (discretization)
        # instantiate once and copy inv_dt in init_weights of PretrainedModel
        self.dt_bias = nn.Parameter(
            torch.ones(self.num_v_heads // self.tp_size),
        )
        self.A_log = nn.Parameter(
            torch.empty(
                divide(self.num_v_heads, self.tp_size),
            )
        )

        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(0)})
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        self.norm = HPURMSNormGated(
            self.head_v_dim,
            eps=self.layer_norm_epsilon,
            group_size=None,
            norm_before_gate=True,
            dtype=config.dtype,
        )

        self.out_proj = RowParallelLinear(
            self.value_dim,
            self.hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def fix_query_key_value_ordering(
        self,
        mixed_qkvz,
        mixed_ba,
    ):
        """
        Derives `query`, `key` and `value` tensors from `mixed_qkvzba`.
        """
        new_tensor_shape_qkvz = mixed_qkvz.size()[:-1] + (
            self.num_k_heads // self.tp_size,
            (
                self.head_k_dim
                + self.head_k_dim
                + (self.head_v_dim + self.head_v_dim)
                * self.num_v_heads
                // self.num_k_heads
            ),
        )
        new_tensor_shape_ba = mixed_qkvz.size()[:-1] + (
            self.num_k_heads // self.tp_size,
            2 * self.num_v_heads // self.num_k_heads,
        )

        mixed_qkvz = mixed_qkvz.view(*new_tensor_shape_qkvz)
        mixed_ba = mixed_ba.view(*new_tensor_shape_ba)

        split_arg_list_qkvz = [
            self.head_k_dim,
            self.head_k_dim,
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
        ]
        split_arg_list_ba = [
            self.num_v_heads // self.num_k_heads,
            self.num_v_heads // self.num_k_heads,
        ]

        # [b, sq, ng, (hn + hn + np/ng * hn + np/ng + np/ng)]
        # --> [b, sq, ng, hn], [b, sq, ng, hn], [b, sq, ng, np/ng * hn],
        #  [b, sq, ng, np/ng * hn], [b, sq, ng, np/ng], [b, sq, ng, np/ng]
        # print(f"mixed_qkvz.shape: {mixed_qkvz.shape}, mixed_ba.shape: {mixed_ba.shape}")
        # print(f"split section: {split_arg_list_qkvz} {split_arg_list_ba}")
        (query, key, value, z) = torch.split(mixed_qkvz, split_arg_list_qkvz, dim=-1)
        (b, a) = torch.split(mixed_ba, split_arg_list_ba, dim=-1)

        # [b, sq, ng, np/ng * hn] -> [b, sq, np, hn]
        value = value.reshape(value.size(0), -1, self.head_v_dim)
        z = z.reshape(z.size(0), -1, self.head_v_dim)
        b = b.reshape(b.size(0), self.num_v_heads // self.tp_size)
        a = a.reshape(a.size(0), self.num_v_heads // self.tp_size)

        return query, key, value, z, b, a

    def rearrange_mixed_qkv(self, mixed_qkv):
        if mixed_qkv is None:
            return None, None, None
        query, key, value = torch.split(
            mixed_qkv,
            [
                self.key_dim // self.tp_size,
                self.key_dim // self.tp_size,
                self.value_dim // self.tp_size,
            ],
            dim=-1,
        )
        query, key = map(
            lambda x: rearrange(x, "l (h d) -> 1 l h d", d=self.head_k_dim),
            (query, key),
        )
        value = rearrange(value, "l (h d) -> 1 l h d", d=self.head_v_dim)
        return query.contiguous(), key.contiguous(), value.contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        # output: torch.Tensor,
    ):
        # return torch.ops.vllm.gdn_attention(
        #     hidden_states,
        #     output,
        #     self.prefix,
        # )
        return self._forward(hidden_states)

    def _forward(
        self,
        hidden_states: torch.Tensor,
        # output: torch.Tensor,
    ):
        forward_context = get_forward_context()
        attn_metadata: AttentionMetadata = forward_context.attn_metadata

        if attn_metadata is None:
            # V1 profile run
            return
        
        conv_state = self.conv_state
        ssm_state = self.ssm_state

        # print(f"attn_metadata in py: {attn_metadata}")
        # assert isinstance(attn_metadata, dict)
        # attn_metadata = attn_metadata[self.prefix]
        # assert isinstance(attn_metadata, GDNAttentionMetadata)
        # has_initial_state = attn_metadata.has_initial_state
        # spec_query_start_loc = attn_metadata.spec_query_start_loc
        # non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
        # spec_sequence_masks = attn_metadata.spec_sequence_masks
        # spec_token_indx = attn_metadata.spec_token_indx
        # non_spec_token_indx = attn_metadata.non_spec_token_indx
        # spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor  # noqa: E501
        # non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        # self_kv_cache = self.kv_cache[forward_context.virtual_engine]
        # conv_state = self_kv_cache[0].transpose(-1, -2)
        # ssm_state = self_kv_cache[1]
        # num_actual_tokens = attn_metadata.num_actual_tokens
        # num_accepted_tokens = attn_metadata.num_accepted_tokens

        # 1. Set up dimensions for reshapes later
        projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
        projected_states_ba, _ = self.in_proj_ba(hidden_states)
        query, key, value, z, b, a = self.fix_query_key_value_ordering(
            projected_states_qkvz, projected_states_ba
        )
        query, key, value = map(
            lambda x: rearrange(x, "l p d -> l (p d)"), (query, key, value)
        )
        mixed_qkv = torch.cat((query, key, value), dim=-1)
        
        mamba_cache_prefill_indices = attn_metadata.mamba_cache_prefill_indices
        # 对于prefill阶段，输入会是[y_0, y_1, y_2, -1, ..., -1](prompt里3个token),
        # 从最后取值显然不合理，所以需要index去提取相应的位置？
        # 那么应该是prefill_lens，从后往前取后面的state_len个
        # 但同样需要index，到时候方便存回cache。应该就要1个？
        
        
        mamba_cache_decode_indices = attn_metadata.mamba_cache_decode_indices
        # 对于decode而言，输入往往是[y_i, z_j, -1, ..., -1]这种形式(两组prompt, i, j都是最后的token位置)，
        # 这时候用的是更新，同样需要index去取相应的conv state。这个应该是多个
        
        #对于conv state cache而言，这个应该要成为一个全局变量？因为每个matadata都是单独的，如果不存根本取不到
        

        # torch.hpu.synchronize()
        # 算了，先不考虑merged prefill，按一个一个来
        
        if self.conv1d_weight is None:
            self.conv1d_weight = self.conv1d.weight.squeeze(1).transpose(
                0, 1).flatten().reshape(self.conv_kernel_size,
                                        self.conv_dim // self.tp_size).float()
            del self.conv1d.weight
        
        
        if attn_metadata.is_prompt:
            actual_tokens, qkv_dim = mixed_qkv.shape
            conv_state_indices = attn_metadata.conv_state_indices
            prefill_conv_state = torch.index_select(
                mixed_qkv.reshape(-1, qkv_dim),
                dim=0,
                index=conv_state_indices).reshape(1, -1, qkv_dim) # 目前bs=1
            # 噢，用的是conv state indice，这个是啥规律来着？
            # 这个conv idx被pad过吗？
            conv_state.index_copy_(dim=0,
                                   index=mamba_cache_prefill_indices,
                                   source=prefill_conv_state)
            # will fallback to cpu?
            # 这里应该确实是index？but only 1 here

            # print(f"mixed_qkv.shape: {mixed_qkv.shape}, conv_state.shape: {conv_state.shape}")
            mixed_qkv_with_pad = F.pad(mixed_qkv,
                                       (0, 0, self.conv_kernel_size - 1, 0))
            # print(f"mixed_qkv_with_pad.shape: {mixed_qkv_with_pad.shape} {mixed_qkv_with_pad.dtype}")
            for idx in range(self.conv_kernel_size):
                qkv_slice = mixed_qkv_with_pad[idx:(idx + actual_tokens), :]
                conv1d_weight_slice = self.conv1d_weight[idx]
                qkv_conv = qkv_slice * conv1d_weight_slice
                if idx == 0:
                    mixed_qkv_non_spec = qkv_conv
                else:
                    mixed_qkv_non_spec.add_(qkv_conv)

            mixed_qkv_non_spec = F.silu(mixed_qkv_non_spec).to(self.config.dtype)
            # print(f"mixed_qkv_non_spec.shape after F.silu: {mixed_qkv_non_spec.shape} {mixed_qkv_non_spec.dtype}")
            # mixed_qkv_non_spec = F.conv1d(
            #     mixed_qkv.unsqueeze(0).transpose(1, 2).contiguous(),
            #     self.conv1d.weight.contiguous().float(),
            #     bias=None,
            #     padding=self.conv_kernel_size - 1,
            #     groups=(self.conv_dim // self.tp_size))
            # mixed_qkv_non_spec = F.silu(mixed_qkv_non_spec)
            # mixed_qkv_non_spec = \
            #     mixed_qkv_non_spec[:, :, :actual_tokens].transpose(1, 2).reshape(
            #         actual_tokens, qkv_dim)

        else:
            mixed_qkv_non_spec, cur_conv_state = torch_causal_conv1d_update(
                mixed_qkv,
                conv_state,
                self.conv1d_weight,
                self.conv1d.bias,
                conv_state_indices=mamba_cache_decode_indices,
            )
            conv_state.index_copy_(0, mamba_cache_decode_indices,
                                   cur_conv_state)
            # will fallback to cpu?
        
        query, key, value = torch.split(
            mixed_qkv_non_spec,
            [
                self.key_dim // self.tp_size,
                self.key_dim // self.tp_size,
                self.value_dim // self.tp_size,
            ],
            dim=-1,
        )
        query_non_spec = query.reshape(1, query.shape[0], -1,
                                       self.head_k_dim)
        key_non_spec = key.reshape(1, key.shape[0], -1,
                                   self.head_k_dim)
        value_non_spec = value.reshape(1, value.shape[0], -1,
                                       self.head_v_dim)
        
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        if self.num_v_heads // self.num_k_heads > 1:
            query_non_spec = query_non_spec.repeat_interleave(
                self.num_v_heads // self.num_k_heads, dim=2)
            key_non_spec = key_non_spec.repeat_interleave(self.num_v_heads //
                                                          self.num_k_heads,
                                                          dim=2)

        if attn_metadata.is_prompt:
            # Do we need to think about multiple prefills? like merged_prefill
            core_attn_out, last_recurrent_state = (
                torch_chunk_gated_delta_rule(
                    query_non_spec,
                    key_non_spec,
                    value_non_spec,
                    g=g.unsqueeze(0),
                    beta=beta.unsqueeze(0),
                    eye_constant=self.eye_constant,
                    chunk_size=self.chunk_size,
                    initial_state=None,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                ))
            ssm_state.index_copy_(dim=0,
                                  index=mamba_cache_prefill_indices,
                                  source=last_recurrent_state)
        else:
            recurrent_state = torch.index_select(
                ssm_state,
                dim=0,
                index=mamba_cache_decode_indices,
            )
            core_attn_out, last_recurrent_state = (
                torch_recurrent_gated_delta_rule(
                    query_non_spec,
                    key_non_spec,
                    value_non_spec,
                    g=g.unsqueeze(0),
                    beta=beta.unsqueeze(0),
                    recurrent_state=recurrent_state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                ))
            ssm_state.index_copy_(
                dim=0,
                index=mamba_cache_decode_indices,
                source=last_recurrent_state,
            )

        z_shape_og = z.shape
        # reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        core_attn_out = self.norm(core_attn_out, z).to(hidden_states.dtype)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], -1)

        # print(f"core_attn_out.shape in deltanet: {core_attn_out.shape} {core_attn_out.device}")
        # print(f"[rank {torch.distributed.get_rank()}] x.shape={core_attn_out.shape} x.numel={core_attn_out.numel} x.device={core_attn_out.device} x.dtype={core_attn_out.dtype}")
        # print(f"[rank {torch.distributed.get_rank()}] weight.shape={self.out_proj.weight.shape} numel={self.out_proj.weight.numel()} device={self.out_proj.weight.device} \
        #     dtype={self.out_proj.weight.dtype} requires_grad={self.out_proj.weight.requires_grad}")
        # torch.hpu.synchronize()
        output, _ = self.out_proj(core_attn_out)
        return output
        
        # # 2. Convolution sequence transformation
        # conv_weights = self.conv1d.weight.view(
        #     self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        # )

        # if attn_metadata.is_prompt is not None:
        #     if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
        #         mixed_qkv_spec = mixed_qkv
        #         mixed_qkv_non_spec = None
        #     else:
        #         mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
        #         mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
        # else:
        #     mixed_qkv_spec = None
        #     mixed_qkv_non_spec = mixed_qkv

        # # 2.1: process the mutli-query part
        # if spec_sequence_masks is not None:
        #     mixed_qkv_spec = torch_causal_conv1d_update(
        #         mixed_qkv_spec,
        #         conv_state,
        #         conv_weights,
        #         self.conv1d.bias,
        #         self.activation,
        #         conv_state_indices=spec_state_indices_tensor[:, 0][
        #             : attn_metadata.num_spec_decodes
        #         ],
        #         num_accepted_tokens=num_accepted_tokens,
        #         query_start_loc=spec_query_start_loc,
        #         max_query_len=spec_state_indices_tensor.size(-1),
        #         validate_data=False,
        #     )
        # else:
        #     mixed_qkv_non_spec, cur_conv_state = causal_conv1d_update(
        #         mixed_qkv,
        #         conv_state,
        #         self.conv1d.weight.float(),
        #         self.conv1d.bias,
        #         self.activation,
        #         conv_state_indices=mamba_cache_decode_indices,
        #     )
        #     conv_state.index_copy_(0, mamba_cache_decode_indices,
        #                            cur_conv_state)

        # # 2.2: process the remaining part
        # if attn_metadata.num_prefills > 0:
        #     mixed_qkv_non_spec_T = mixed_qkv_non_spec.transpose(0, 1)
        #     # - "cache_indices" updates the conv_state cache in positions
        #     #   pointed to by "state_indices_tensor"
        #     mixed_qkv_non_spec = causal_conv1d_fn(
        #         mixed_qkv_non_spec_T,
        #         conv_weights,
        #         self.conv1d.bias,
        #         activation=self.activation,
        #         conv_states=conv_state,
        #         has_initial_state=has_initial_state,
        #         cache_indices=non_spec_state_indices_tensor,
        #         query_start_loc=non_spec_query_start_loc,
        #         metadata=attn_metadata,
        #     ).transpose(0, 1)
        # elif attn_metadata.num_decodes > 0:
        #     mixed_qkv_non_spec = causal_conv1d_update(
        #         mixed_qkv_non_spec,
        #         conv_state,
        #         conv_weights,
        #         self.conv1d.bias,
        #         self.activation,
        #         conv_state_indices=non_spec_state_indices_tensor[
        #             : attn_metadata.num_decodes
        #         ],
        #         validate_data=True,
        #     )
        # else:
        #     mixed_qkv_non_spec = None

        # query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(mixed_qkv_spec)
        # query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(
        #     mixed_qkv_non_spec
        # )

        # beta = b.sigmoid()
        # # g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        # g = fused_gdn_gating(self.A_log, a, self.dt_bias)
        # g, beta = map(lambda x: rearrange(x, "l d -> 1 l d"), (g, beta))

        # if spec_sequence_masks is not None:
        #     if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
        #         g_spec = g
        #         beta_spec = beta
        #         g_non_spec = None
        #         beta_non_spec = None
        #     else:
        #         g_spec = g.index_select(1, spec_token_indx)
        #         beta_spec = beta.index_select(1, spec_token_indx)
        #         g_non_spec = g.index_select(1, non_spec_token_indx)
        #         beta_non_spec = beta.index_select(1, non_spec_token_indx)
        # else:
        #     g_spec = None
        #     beta_spec = None
        #     g_non_spec = g
        #     beta_non_spec = beta

        # # 3. Recurrent attention

        # # 3.1: process the mutlti-query part
        # if spec_sequence_masks is not None:
        #     core_attn_out_spec, last_recurrent_state = torch_recurrent_gated_delta_rule(
        #         q=query_spec,
        #         k=key_spec,
        #         v=value_spec,
        #         g=g_spec,
        #         beta=beta_spec,
        #         recurrent_state=last_recurrent_state,
        #         # initial_state=ssm_state,
        #         # inplace_final_state=True,
        #         # cu_seqlens=spec_query_start_loc[: attn_metadata.num_spec_decodes + 1],
        #         # ssm_state_indices=spec_state_indices_tensor,
        #         # num_accepted_tokens=num_accepted_tokens,
                
        #         use_qk_l2norm_in_kernel=True,
        #     )
        # else:
        #     core_attn_out_spec, last_recurrent_state = None, None

        # # 3.2: process the remaining part
        # if attn_metadata.num_prefills > 0:
        #     initial_state = ssm_state[non_spec_state_indices_tensor].contiguous()
        #     initial_state[~has_initial_state, ...] = 0
        #     (
        #         core_attn_out_non_spec,
        #         last_recurrent_state,
        #     ) = torch_chunk_gated_delta_rule(
        #         q=query_non_spec,
        #         k=key_non_spec,
        #         v=value_non_spec,
        #         g=g_non_spec,
        #         beta=beta_non_spec,
        #         initial_state=initial_state,
        #         output_final_state=True,
        #         cu_seqlens=non_spec_query_start_loc,
        #         # head_first=False,
        #         use_qk_l2norm_in_kernel=True,
        #     )
        #     # Init cache
        #     ssm_state[non_spec_state_indices_tensor] = last_recurrent_state.to(
        #         ssm_state.dtype
        #     )
        # elif attn_metadata.num_decodes > 0:
        #     core_attn_out_non_spec, last_recurrent_state = (
        #         torch_recurrent_gated_delta_rule(
        #             q=query_non_spec,
        #             k=key_non_spec,
        #             v=value_non_spec,
        #             g=g_non_spec,
        #             beta=beta_non_spec,
        #             recurrent_state=last_recurrent_state,
        #             # initial_state=ssm_state,
        #             # inplace_final_state=True,
        #             # cu_seqlens=non_spec_query_start_loc[
        #             #     : attn_metadata.num_decodes + 1
        #             # ],
        #             # ssm_state_indices=non_spec_state_indices_tensor,
        #             use_qk_l2norm_in_kernel=True,
        #         )
        #     )
        # else:
        #     core_attn_out_non_spec, last_recurrent_state = None, None

        # # Merge core attention output
        # if spec_sequence_masks is not None and core_attn_out_non_spec is not None:
        #     core_attn_out = torch.empty(
        #         (1, num_actual_tokens, *core_attn_out_spec.shape[2:]),
        #         dtype=core_attn_out_non_spec.dtype,
        #         device=core_attn_out_non_spec.device,
        #     )
        #     core_attn_out.index_copy_(1, spec_token_indx, core_attn_out_spec)
        #     core_attn_out.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)

        # elif spec_sequence_masks is not None:
        #     core_attn_out = core_attn_out_spec
        # else:
        #     core_attn_out = core_attn_out_non_spec

        # z_shape_og = z.shape
        # # reshape input data into 2D tensor
        # core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        # z = z.reshape(-1, z.shape[-1])
        # core_attn_out = self.norm(core_attn_out, z)
        # core_attn_out = core_attn_out.reshape(z_shape_og)
        # core_attn_out = rearrange(core_attn_out, "... h d -> ... (h d)")

        # output[:num_actual_tokens], _ = self.out_proj(core_attn_out)


class Qwen3NextAttention(nn.Module):
    def __init__(
        self,
        config: Qwen3NextConfig,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim or (self.hidden_size // self.num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        self.attn_output_gate = getattr(config, "attn_output_gate", True)
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=getattr(config, "qkv_bias", False),
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        # self.out_proj = RowParallelLinear(
        #     self.value_dim,
        #     self.hidden_size,
        #     bias=False,
        #     input_is_parallel=True,
        #     quant_config=quant_config,
        #     prefix=f"{prefix}.out_proj",
        # )
        
        # o_proj_in_size = self.total_num_heads * self.head_dim
        # self.o_proj = torch.nn.Linear(o_proj_in_size, \
        #                               config.hidden_size, bias=False)
        
        # self.out_weight = None
        

        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            max_position=config.max_position_embeddings,
            base=config.rope_theta,
            rope_scaling=config.rope_scaling,
            partial_rotary_factor=config.partial_rotary_factor,
            dual_chunk_attention_config=self.dual_chunk_attention_config,
        )

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            **{
                "layer_idx": extract_layer_index(prefix),
                "dual_chunk_attention_config": self.dual_chunk_attention_config,
            }
            if self.dual_chunk_attention_config
            else {},
        )

        self.q_norm = Qwen3NextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3NextRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        # output: torch.Tensor,
        hidden_states: torch.Tensor,
    ):
        
        seq, _ = hidden_states.shape
        qkv, _ = self.qkv_proj(hidden_states)
        # torch.hpu.synchronize()

        if self.attn_output_gate:
            q_gate, k, v = qkv.split(
                [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
            )
            orig_shape = q_gate.shape[:-1]
            q_gate = q_gate.view(*orig_shape, self.num_heads, -1)
            q, gate = torch.chunk(q_gate, 2, dim=-1)
            q = q.reshape(*orig_shape, -1)
            gate = gate.reshape(*orig_shape, -1)
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(
            -1, self.num_heads * self.head_dim
        )
        k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(
            -1, self.num_kv_heads * self.head_dim
        )

        q, k = self.rotary_emb(positions, q, k)

        # torch.hpu.synchronize()
        attn_output = self.attn(q, k, v)

        if self.attn_output_gate:
            gate = torch.sigmoid(gate)
            attn_output = attn_output * gate

        # torch.hpu.synchronize()
        # print(f"attn_output.shape in attention: {attn_output.shape} {attn_output.device}")
        # print(f"[rank {torch.distributed.get_rank()}] x.shape={attn_output.shape} x.numel={attn_output.numel} x.device={attn_output.device} attn_output.dtype={attn_output.dtype}")
        # print(f"type of self.o_proj: {self.o_proj} {type(self.o_proj)}")
        
        
        output, _ = self.o_proj(attn_output)
        
        # print(f"[rank {torch.distributed.get_rank()}] weight.shape={self.o_proj.weight.shape} numel={self.o_proj.weight.numel()} device={self.o_proj.weight.device} \
        #     dtype={self.o_proj.weight.dtype} requires_grad={self.o_proj.weight.requires_grad}")
        # attn_output = attn_output.reshape(-1, attn_output.shape[-1]).contiguous()
        # output_dtype = attn_output.dtype
        # attn_output += 0
        # if self.out_weight is None:
        #     if self.tp_size > 1:
        #         self.out_weight = self.o_proj.weight.data.chunk(
        #                 self.tp_size, dim=1)[self.tp_rank].contiguous()
        #     else:
        #         self.out_weight = self.o_proj.weight.data.contiguous()
        #     del self.o_proj.weight
        
        
        # output_parallel = torch.nn.functional.linear(
        #     attn_output,
        #     self.out_weight,
        #     bias=None,
        # )
        # output_parallel = output_parallel.to(output_dtype)
        
        # output = tensor_model_parallel_all_reduce(output_parallel) if self.tp_size > 1 else output_parallel
        # torch.hpu.synchronize()
        
        # return attn_output
        return output

    # def forward(
    #     self,
    #     positions: torch.Tensor,
    #     hidden_states: torch.Tensor,
    # ):
    #     bs, seq, _ = hidden_states.shape
    #     qkv, _ = self.qkv_proj(hidden_states)

    #     if self.attn_output_gate:
    #         q_gate, k, v = qkv.split(
    #             [self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
    #         orig_shape = q_gate.shape[:-1]
    #         q_gate = q_gate.view(*orig_shape, self.num_heads, -1)
    #         q, gate = torch.chunk(q_gate, 2, dim=-1)
    #         q = q.reshape(*orig_shape, -1)
    #         gate = gate.reshape(*orig_shape, -1)
    #     else:
    #         q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size],
    #                             dim=-1)

    #     q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(
    #         -1, self.num_heads * self.head_dim)
    #     k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(
    #         -1, self.num_kv_heads * self.head_dim)

    #     q, k = self.rotary_emb(positions, q, k)

    #     q = q.reshape(bs, seq, -1)
    #     k = k.reshape(bs, seq, -1)

    #     attn_output = self.attn(q, k, v)

    #     if self.attn_output_gate:
    #         gate = torch.sigmoid(gate)
    #         attn_output = attn_output * gate

    #     output, _ = self.o_proj(attn_output)

    #     return output



class Qwen3NextDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super().__init__()

        config = vllm_config.model_config.hf_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        speculative_config = vllm_config.speculative_config

        self.layer_type = layer_type
        self.layer_idx = extract_layer_index(prefix)

        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3NextGatedDeltaNet(
                vllm_config,
                config,
                model_config=model_config,
                cache_config=cache_config,
                quant_config=quant_config,
                speculative_config=speculative_config,
                prefix=f"{prefix}.linear_attn",
            )
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3NextAttention(
                config,
                model_config=model_config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
            )
        else:
            raise ValueError(f"Invalid layer_type {self.layer_type}")

        mlp_only_layers = (
            [] if not hasattr(config, "mlp_only_layers") else config.mlp_only_layers
        )
        if (self.layer_idx not in mlp_only_layers) and (
            config.num_experts > 0
            and (self.layer_idx + 1) % config.decoder_sparse_step == 0
        ):
            self.mlp = Qwen3NextSparseMoeBlock(
                vllm_config=vllm_config,
                prefix=f"{prefix}.mlp",
            )
        else:
            self.mlp = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
            )

        self.input_layernorm = Qwen3NextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = Qwen3NextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self.layer_scale = getattr(config, "layer_scale", False)
        if self.layer_scale:
            self.attn_layer_scale = torch.nn.Parameter(
                torch.zeros(
                    1,
                    1,
                    config.hidden_size,
                    dtype=config.dtype,
                ),
            )
            self.ffn_layer_scale = torch.nn.Parameter(
                torch.zeros(
                    1,
                    1,
                    config.hidden_size,
                    dtype=config.dtype,
                ),
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor = None,
        **kwargs: object,
    ):
        # print(f"hidden_states: {hidden_states.shape} residual: \
            #   {residual.shape if residual is not None else None} positions: \
            #   {positions.shape if positions is not None else None}")
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        # self_attention_output = torch.empty_like(hidden_states)
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(
                hidden_states=hidden_states,
                # output=self_attention_output,
            )
        elif self.layer_type == "full_attention":
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                # output=self_attention_output,
                positions=positions,
            )
        else:
            raise ValueError("Invalid layer_type")
        # hidden_states = self_attention_output

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (
                    self.attn_layer_scale.to(hidden_states.dtype)[0] + 1
                )
            else:
                hidden_states = hidden_states * (
                    self.attn_layer_scale.to(hidden_states.dtype) + 1
                )

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (
                    self.ffn_layer_scale.to(hidden_states.dtype)[0] + 1
                )
            else:
                assert len(hidden_states.shape) == len(self.ffn_layer_scale.shape), (
                    f"shape must be the same {len(hidden_states.shape)}, "
                    f"{len(self.ffn_layer_scale.shape)}"
                )
                hidden_states = hidden_states * (
                    self.ffn_layer_scale.to(hidden_states.dtype) + 1
                )

        return hidden_states, residual


@support_torch_compile
class Qwen3NextModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config: Qwen3NextConfig = vllm_config.model_config.hf_config
        parallel_config = vllm_config.parallel_config
        lora_config = vllm_config.lora_config
        eplb_config = parallel_config.eplb_config
        self.num_redundant_experts = eplb_config.num_redundant_experts

        self.config = config
        lora_vocab = (
            (lora_config.lora_extra_vocab_size * (lora_config.max_loras or 1))
            if lora_config
            else 0
        )
        self.vocab_size = config.vocab_size + lora_vocab

        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            config.hidden_size,
            org_num_embeddings=config.vocab_size,
        )

        def get_layer(prefix: str):
            return Qwen3NextDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[extract_layer_index(prefix)],
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

        if get_pp_group().is_last_rank:
            self.norm = Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.get_input_embeddings(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        return SharedFusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
            num_redundant_experts=self.num_redundant_experts,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        expert_params_mapping = self.get_expert_mapping()
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue

            if name.startswith("mtp."):
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue

                if "mlp.experts" in name:
                    continue

                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                # Skip layers on other devices.
                if is_pp_missing_parameter(name, self):
                    continue
                # name = apply_attn_prefix(name, params_dict)
                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)
                    # Skip layers on other devices.
                    if is_pp_missing_parameter(name, self):
                        continue
                    # Skip loading extra bias for GPTQ models.
                    if (
                        name.endswith(".bias") or name.endswith("_bias")
                    ) and name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    break
                else:
                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    if is_pp_missing_parameter(name, self):
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class Qwen3NextForCausalLM(
    nn.Module, HasInnerState, SupportsLoRA, SupportsPP, MixtureOfExperts, IsHybrid
):
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        lora_config = vllm_config.lora_config
        scheduler_config = vllm_config.scheduler_config
        assert not cache_config.enable_prefix_caching, (
            "Qwen3Next currently does not support prefix caching"
        )
        self.quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.scheduler_config = scheduler_config
        self.model = Qwen3NextModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.unpadded_vocab_size = config.vocab_size
        if lora_config:
            self.unpadded_vocab_size += lora_config.lora_extra_vocab_size
        self.lm_head = ParallelLMHead(
            self.unpadded_vocab_size,
            config.hidden_size,
            org_num_embeddings=config.vocab_size,
            padding_size=DEFAULT_VOCAB_PADDING_SIZE
            # We need bigger padding if using lora for kernel
            # compatibility
            if not lora_config
            else lora_config.lora_vocab_padding_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            self.unpadded_vocab_size, config.vocab_size
        )
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        # Set MoE hyperparameters
        self.expert_weights = []

        self.moe_layers: list[SharedFusedMoE] = []
        example_layer = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue

            assert isinstance(layer, Qwen3NextDecoderLayer)
            if isinstance(layer.mlp, Qwen3NextSparseMoeBlock):
                example_layer = layer.mlp
                self.moe_layers.append(layer.mlp.experts)

        if example_layer is None:
            raise RuntimeError("No Qwen3Next layer found in the model.layers.")

        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = 1
        self.num_shared_experts = 0
        self.num_logical_experts = example_layer.n_logical_experts
        self.num_physical_experts = example_layer.n_physical_experts
        self.num_local_physical_experts = example_layer.n_local_physical_experts
        self.num_routed_experts = example_layer.n_routed_experts
        self.num_redundant_experts = example_layer.n_redundant_experts

    def set_eplb_state(
        self,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        for layer_idx, layer in enumerate(self.moe_layers):
            # Register the expert weights.
            self.expert_weights.append(layer.get_expert_weights())
            layer.set_eplb_state(
                moe_layer_idx=layer_idx,
                expert_load_view=expert_load_view,
                logical_to_physical_map=logical_to_physical_map,
                logical_replica_count=logical_replica_count,
            )

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.model.layers:
            if isinstance(layer.mlp, Qwen3NextSparseMoeBlock):
                moe = layer.mlp
                moe.n_local_physical_experts = num_local_physical_experts
                moe.n_physical_experts = num_physical_experts
                moe.n_redundant_experts = self.num_redundant_experts
                moe.experts.update_expert_map()

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ):
        
        # print(f"input_ids: {input_ids.shape} {input_ids.dtype} positions: {positions.shape} {positions.dtype} \
        #       inputs_embeds: {inputs_embeds.shape if inputs_embeds is not None else None}")
        if len(input_ids.shape) == 2 and input_ids.shape[0] == 1:
            input_ids = input_ids.squeeze(0)
        if positions is not None and len(positions.shape) == 2 and positions.shape[0] == 1:
            positions = positions.squeeze(0)
        if inputs_embeds is not None and len(inputs_embeds.shape) == 3 and \
           inputs_embeds.shape[0] == 1:
            inputs_embeds = inputs_embeds.squeeze(0)
        hidden_states = self.model(    
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

        return hidden_states

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype, vllm_config.cache_config.mamba_cache_dtype
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: "VllmConfig"
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=["mtp."],
        )
        return loader.load_weights(weights)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()


def gdn_attention(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    self._forward(hidden_states=hidden_states, output=output)


def gdn_attention_fake(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    return


direct_register_custom_op(
    op_name="gdn_attention",
    op_func=gdn_attention,
    mutates_args=["output"],
    fake_impl=gdn_attention_fake,
)


# g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
@triton.jit
def fused_gdn_gating_kernel(
    g,
    A_log,
    a,
    dt_bias,
    seq_len,
    NUM_HEADS: tl.constexpr,
    beta: tl.constexpr,
    threshold: tl.constexpr,
    BLK_HEADS: tl.constexpr,
):
    i_b, i_s, i_d = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    head_off = i_d * BLK_HEADS + tl.arange(0, BLK_HEADS)
    off = i_b * seq_len * NUM_HEADS + i_s * NUM_HEADS + head_off
    mask = head_off < NUM_HEADS
    blk_A_log = tl.load(A_log + head_off, mask=mask)
    blk_a = tl.load(a + off, mask=mask)
    blk_bias = tl.load(dt_bias + head_off, mask=mask)
    # If the model is loaded in fp16, without the .float() here, A might be -inf
    x = blk_a.to(tl.float32) + blk_bias.to(tl.float32)
    softplus_x = tl.where(
        beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x
    )
    blk_g = -tl.exp(blk_A_log.to(tl.float32)) * softplus_x
    tl.store(g + off, blk_g.to(g.dtype.element_ty), mask=mask)


def fused_gdn_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
) -> torch.Tensor:
    batch, num_heads = a.shape
    seq_len = 1
    grid = (batch, seq_len, triton.cdiv(num_heads, 8))
    g = torch.empty_like(a, dtype=torch.float32)
    fused_gdn_gating_kernel[grid](
        g, A_log, a, dt_bias, seq_len, num_heads, beta, threshold, 8, num_warps=1
    )
    return g
