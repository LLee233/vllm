#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include <torch/library.h>

#include <cstring>
#include <type_traits>
#include <vector>

// Forward declarations of other SGL kernels used here
std::tuple<at::Tensor, at::Tensor> fused_gating_cpu(
    const at::Tensor& key,
    const at::Tensor& query,
    const at::Tensor& value_proj,
    const at::Tensor& norm1_w,
    const at::Tensor& norm2_w,
    const at::Tensor& conv_norm_w,
    double gate_norm_eps,
    double conv_norm_eps);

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

at::Tensor
weight_packed_linear(at::Tensor& mat1, at::Tensor& mat2, const std::optional<at::Tensor>& bias, bool is_vnni);

namespace {

at::Tensor compute_hashes(
    const at::Tensor& input_ids,
    const at::Tensor& lookup_table,
    const at::Tensor& multipliers,
    const at::Tensor& vocab_sizes,
    const at::Tensor& offsets,
    int64_t pad_id,
    int64_t max_ngram_size,
    int64_t n_head_per_ngram) {
  RECORD_FUNCTION("engram::compute_hashes", std::vector<c10::IValue>({input_ids, lookup_table, vocab_sizes}));

  // Ensure contiguous tensors for raw pointer access
  TORCH_CHECK(input_ids.is_contiguous(), "input_ids must be contiguous");
  TORCH_CHECK(lookup_table.is_contiguous(), "lookup_table must be contiguous");
  TORCH_CHECK(multipliers.is_contiguous(), "multipliers must be contiguous");
  TORCH_CHECK(vocab_sizes.is_contiguous(), "vocab_sizes must be contiguous");
  TORCH_CHECK(offsets.is_contiguous(), "offsets must be contiguous");

  TORCH_CHECK(input_ids.device().is_cpu(), "input_ids must be CPU");
  TORCH_CHECK(lookup_table.device().is_cpu(), "lookup_table must be CPU");

  const auto B = input_ids.size(0);
  const auto L = input_ids.size(1);
  const auto total_heads = (max_ngram_size - 1) * n_head_per_ngram;

  auto output = at::empty({B, L, total_heads}, input_ids.options());

  const int64_t* in_ptr = input_ids.data_ptr<int64_t>();
  const int64_t* lut_ptr = lookup_table.data_ptr<int64_t>();
  const int64_t* m_ptr = multipliers.data_ptr<int64_t>();
  const int64_t* v_ptr = vocab_sizes.data_ptr<int64_t>();
  const int64_t* o_ptr = offsets.data_ptr<int64_t>();
  int64_t* out_ptr = output.data_ptr<int64_t>();

  using Vec = at::vec::Vectorized<int64_t>;
  constexpr int64_t V_size = Vec::size();

  at::parallel_for(0, B * L, 0, [&](int64_t start, int64_t end) {
    alignas(64) int64_t temp_buffer[V_size];
    int64_t i = start;
    while (i < end) {
      int64_t b = i / L;
      int64_t l = i % L;
      const int64_t* current_seq_ptr = in_ptr + b * L;
      int64_t* out_row = out_ptr + i * total_heads;
      const int64_t* in_row_start = in_ptr + b * L;

      auto get_compressed = [&](int64_t val) { return (val >= 0) ? lut_ptr[val] : val; };

      int64_t val_0 = get_compressed(in_row_start[l]);
      int64_t mix = val_0 * m_ptr[0];

      int64_t out_idx = 0;

#pragma unroll
      for (int64_t n = 2; n <= max_ngram_size; ++n) {
        int64_t k = n - 1;
        int64_t offset_idx = l - k;

        int64_t val;
        if (offset_idx >= 0) {
          val = get_compressed(in_row_start[offset_idx]);
        } else {
          val = pad_id;
        }

        mix ^= (val * m_ptr[k]);

        const int64_t* v_row = v_ptr + (n - 2) * n_head_per_ngram;

#pragma unroll
        for (int64_t j = 0; j < n_head_per_ngram; ++j) {
          int64_t mod = v_row[j];
          int64_t rem = mix % mod;
          rem += (rem >> 63) & mod;
          out_row[out_idx] = rem + o_ptr[out_idx];
          out_idx++;
        }
      }
      i++;
    }
  });

  return output;
}

}  // namespace

// TODO:
// Add more checks to make engram_forward_cpu more general
at::Tensor engram_forward_cpu(
    const at::Tensor& hidden_states,      // (B, L, H, D)
    const at::Tensor& input_ids,          // (B, L) int64
    const at::Tensor& lookup_table,       // (vocab) int64
    const at::Tensor& multipliers,        // (max_ngram) int64
    const at::Tensor& vocab_sizes,        // (max_ngram-1, n_head) int64
    const at::Tensor& offsets,            // (num_heads) int64
    const at::Tensor& embedding_weight,   // (total_N, D_head)
    const at::Tensor& value_proj_weight,  // (hidden, engram_hidden) packed
    const at::Tensor& value_proj_bias,    // (hidden)
    const at::Tensor& key_proj_weight,    // (hc_mult, hidden, engram_hidden) packed
    const at::Tensor& key_proj_bias,      // (hc_mult * hidden)
    const at::Tensor& norm1_weight,       // (hc_mult, hidden)
    const at::Tensor& norm2_weight,       // (hc_mult, hidden)
    const at::Tensor& conv_norm_weight,   // (hc_mult, hidden)
    const at::Tensor& conv_weight,
    int64_t pad_id,
    int64_t max_ngram_size,
    int64_t n_head_per_ngram,
    int64_t kernel_size,
    int64_t dilation,
    double gate_norm_eps,
    double conv_norm_eps,
    bool is_vnni,
    bool silu_activation) {
  TORCH_CHECK(hidden_states.device().is_cpu(), "hidden_states must be CPU");
  TORCH_CHECK(input_ids.device().is_cpu(), "input_ids must be CPU");
  TORCH_CHECK(input_ids.dtype() == at::kLong, "input_ids must be int64");

  if (is_vnni) {
    // Limitation: Currently VNNI path is optimized and tested primarily for BFloat16 on CPU.
    TORCH_CHECK(
        hidden_states.scalar_type() == at::kBFloat16,
        "VNNI layout currently requires BFloat16 input. Got: ",
        hidden_states.toString());
  }

  const auto B = hidden_states.size(0);
  const auto T = hidden_states.size(1);
  const auto H = hidden_states.size(2);
  const auto D = hidden_states.size(3);
  TORCH_CHECK(hidden_states.stride(-1) == 1, "hidden_states last dim must be contiguous");

  // 1. Hash & Embedding Lookup
  auto shifted_ids = compute_hashes(
      input_ids, lookup_table, multipliers, vocab_sizes, offsets, pad_id, max_ngram_size, n_head_per_ngram);
  auto embed = at::embedding(embedding_weight, shifted_ids);
  auto num_heads = shifted_ids.size(-1);
  auto D_head = embed.size(-1);
  auto embeddings = embed.reshape({B * T, num_heads * D_head});  // B, T, num_heads * D_head

  // 2. Value Projection (Batch GEMM) -> (B, T, D)
  // auto value_proj = at::linear(embeddings, value_proj_weight, value_proj_bias); // without pack
  auto value_proj =
      is_vnni ? weight_packed_linear(embeddings, const_cast<at::Tensor&>(value_proj_weight), value_proj_bias, true)
                    .view({B, T, -1})
              : at::linear(embeddings, value_proj_weight, value_proj_bias).view({B, T, -1});

  // 3. Fused Key Projection (Batch GEMM)
  // key_proj_weight: (H, D, E_in) -> Flatten to (H*D, E_in) for single matmul
  // auto fused_key_weight = key_proj_weight.reshape({H * D, -1});
  // auto fused_key_bias = key_proj_bias.reshape({H * D});

  // output: (B, T, H*D) -> View as (B, T, H, D)
  // auto keys = at::linear(embeddings, fused_key_weight, fused_key_bias)
  //                 .view({B, T, H, D}); // without pack
  auto keys = is_vnni ? weight_packed_linear(embeddings, const_cast<at::Tensor&>(key_proj_weight), key_proj_bias, true)
                            .view({B, T, H, D})
                      : at::linear(embeddings, key_proj_weight.reshape({H * D, -1}), key_proj_bias.reshape({H * D}))
                            .view({B, T, H, D});

  // Ensure hidden_states (queries) is contiguous for raw pointer access
  auto queries = hidden_states;

  // 4, 5, 6, 7. Fused Gating & Value Broadcasting & Conv Norm
  // Flatten (H, D) in python? No, they are passed as 2D here.
  // norm1_weight: (hc_mult, hidden) aka (H, D) probably.
  // The kernel expects (H, D).
  auto conv_norm_w = conv_norm_weight.view_symint({H, D});

  // Call directly instead of via Dispatcher
  auto [value, x_norm] = fused_gating_cpu(
      keys, queries, value_proj, norm1_weight, norm2_weight, conv_norm_w, gate_norm_eps, conv_norm_eps);

  // 8. Prepare for Conv1d (flatten H*D and transpose to B, C, T)
  auto x_bct = x_norm.flatten(2).transpose(1, 2);

  // conv_weight should be already packed from python side
  // x_norm flatten as (B, H*D, T) -> x_bct
  // Conv1d output will be (B, H*D, T)
  // value (residual) needs to be (B, H*D, T) to match
  auto value_bct = value.flatten(2).transpose(1, 2);

  auto y_bct = causal_conv1d_fwd_fused_cpu(
      x_bct,
      conv_weight,
      c10::nullopt,    /* bias */
      value_bct,       /* residual */
      c10::nullopt,    /* conv_states */
      c10::nullopt,    /* query_start_loc */
      c10::nullopt,    /* conv_state_indices */
      c10::nullopt,    /* has_initial_state */
      silu_activation, /* silu_activation */
      0,               /* pad_slot_id */
      true,         /* is_vnni: python already handles packing */
      dilation /* dilation */);

  auto y = y_bct.transpose(1, 2).reshape({B, T, H, D}).contiguous();

  return y;
}
