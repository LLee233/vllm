// Torch op registrations for Engram CPU kernels.
// This file is compiled into the _engram_cpu Python extension, which is
// built alongside the XPU extension when VLLM_ENGRAM_CPU=1.
//
// All ops are available via torch.ops._engram_cpu.<op_name>.

#include <torch/library.h>
#include <ATen/ATen.h>

#include "core/registration.h"

#define TORCH_EXTENSION_NAME _engram_cpu

// ---------------------------------------------------------------------------
// Forward declarations  (definitions live in the sibling .cpp files)
// ---------------------------------------------------------------------------
at::Tensor engram_forward_cpu(
    const at::Tensor& hidden_states,
    const at::Tensor& input_ids,
    const at::Tensor& lookup_table,
    const at::Tensor& multipliers,
    const at::Tensor& vocab_sizes,
    const at::Tensor& offsets,
    const at::Tensor& embedding_weight,
    const at::Tensor& value_proj_weight,
    const at::Tensor& value_proj_bias,
    const at::Tensor& key_proj_weight,
    const at::Tensor& key_proj_bias,
    const at::Tensor& norm1_weight,
    const at::Tensor& norm2_weight,
    const at::Tensor& conv_norm_weight,
    const at::Tensor& conv_weight,
    int64_t pad_id,
    int64_t max_ngram_size,
    int64_t n_head_per_ngram,
    int64_t kernel_size,
    int64_t dilation,
    double gate_norm_eps,
    double conv_norm_eps,
    bool is_vnni,
    bool silu_activation);

std::tuple<at::Tensor, at::Tensor> fused_gating_cpu(
    const at::Tensor& keys,
    const at::Tensor& queries,
    const at::Tensor& value_proj,
    const at::Tensor& norm1_w,
    const at::Tensor& norm2_w,
    const at::Tensor& conv_norm_w,
    double eps,
    double conv_eps);

at::Tensor causal_conv1d_weight_pack(const at::Tensor& weight);

at::Tensor causal_conv1d_fwd_cpu(
    const at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& conv_states,
    const std::optional<at::Tensor>& query_start_loc,
    const std::optional<at::Tensor>& conv_state_indices,
    const std::optional<at::Tensor>& has_initial_state,
    bool silu_activation,
    int64_t pad_slot_id,
    bool is_vnni,
    int64_t dilation);

at::Tensor causal_conv1d_fwd_fused_cpu(
    const at::Tensor& x,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& residual,
    const c10::optional<at::Tensor>& conv_states,
    const c10::optional<at::Tensor>& query_start_loc,
    const c10::optional<at::Tensor>& conv_state_indices,
    const c10::optional<at::Tensor>& has_initial_state,
    bool silu_activation,
    int64_t pad_slot_id,
    bool is_vnni,
    int64_t dilation);

at::Tensor convert_weight_packed(at::Tensor& weight);

at::Tensor weight_packed_linear(
    at::Tensor& mat1,
    at::Tensor& mat2,
    const std::optional<at::Tensor>& bias,
    bool is_vnni);

// ---------------------------------------------------------------------------
// Op registrations
// ---------------------------------------------------------------------------
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
// All engram ops require AVX-512 BF16 / VNNI; the cmake file already sets
// CPU_CAPABILITY_AVX512 as a compile definition for every TU in this target,
// so the check below is purely defensive.
#if defined(CPU_CAPABILITY_AVX512)
  ops.def(
      "weight_packed_linear(Tensor(a0!) mat1, Tensor(a1!) mat2, "
      "Tensor(a2!)? bias, bool is_vnni) -> Tensor");
  ops.impl("weight_packed_linear", c10::kCPU, &weight_packed_linear);

  ops.def("convert_weight_packed(Tensor! weight) -> Tensor");
  ops.impl("convert_weight_packed", c10::kCPU, &convert_weight_packed);

  ops.def(
      "engram_forward_cpu("
      "Tensor(a) hidden_states, Tensor(a) input_ids, Tensor(a) lookup_table, "
      "Tensor(a) multipliers, Tensor(a) vocab_sizes, Tensor(a) offsets, "
      "Tensor(a) embedding_weight, Tensor(a) value_proj_weight, "
      "Tensor(a) value_proj_bias, Tensor(a) key_proj_weight, "
      "Tensor(a) key_proj_bias, Tensor(a) norm1_weight, "
      "Tensor(a) norm2_weight, Tensor(a) conv_norm_weight, "
      "Tensor(a) conv_weight, int pad_id, int max_ngram_size, "
      "int n_head_per_ngram, int kernel_size, int dilation, "
      "float gate_norm_eps, float conv_norm_eps, "
      "bool is_vnni, bool silu_activation) -> Tensor");
  ops.impl("engram_forward_cpu", c10::kCPU, &engram_forward_cpu);

  ops.def(
      "fused_gating_cpu("
      "Tensor(a) keys, Tensor(a) queries, Tensor(a) value_proj, "
      "Tensor(a) norm1_w, Tensor(a) norm2_w, Tensor(a) conv_norm_w, "
      "float gate_norm_eps, float conv_norm_eps) -> (Tensor, Tensor)");
  ops.impl("fused_gating_cpu", c10::kCPU, &fused_gating_cpu);

  ops.def("causal_conv1d_weight_pack(Tensor(a) weight) -> Tensor");
  ops.impl("causal_conv1d_weight_pack", c10::kCPU, &causal_conv1d_weight_pack);

  ops.def(
      "causal_conv1d_fwd_cpu("
      "Tensor(a) x, Tensor(a) weight, Tensor(a)? bias, "
      "Tensor(a)? conv_states, Tensor(a)? query_start_loc, "
      "Tensor(a)? cache_indices, Tensor(a)? has_initial_state, "
      "bool silu_activation, int pad_slot_id, bool is_vnni, "
      "int dilation) -> Tensor");
  ops.impl("causal_conv1d_fwd_cpu", c10::kCPU, &causal_conv1d_fwd_cpu);

  ops.def(
      "causal_conv1d_fwd_fused_cpu("
      "Tensor(a) x, Tensor(a) weight, Tensor(a)? bias, Tensor(a)? residual, "
      "Tensor(a)? conv_states, Tensor(a)? query_start_loc, "
      "Tensor(a)? cache_indices, Tensor(a)? has_initial_state, "
      "bool silu_activation, int pad_slot_id, bool is_vnni, "
      "int dilation) -> Tensor");
  ops.impl("causal_conv1d_fwd_fused_cpu", c10::kCPU,
           &causal_conv1d_fwd_fused_cpu);
#endif  // CPU_CAPABILITY_AVX512
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
