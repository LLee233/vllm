import os

import torch

from vllm import LLM, SamplingParams
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)

if __name__ == "__main__":

    # write test for causal_conv1d_fn and causal_conv1d_update
    batch_size = 2
    seq_len = 4
    in_channels = 3 
    out_channels = 5
    kernel_size = 3

    mixed_qkv_non_spec = torch.randn(batch_size, seq_len)
    conv_weights = torch.randn(batch_size, kernel_size)
    conv_states = torch.randn(batch_size, kernel_size - 1)
    query_start_loc = torch.tensor([0,], dtype=torch.int32)
    mixed_qkv_non_spec = causal_conv1d_fn(
                    mixed_qkv_non_spec,
                    conv_weights,
                    None,
                    activation=None,
                    conv_states=conv_states,
                    has_initial_state=None,
                    cache_indices=None,
                    query_start_loc=query_start_loc,
                    metadata=None,
                )
    print("Output of causal_conv1d_fn without states:")
    print(mixed_qkv_non_spec)