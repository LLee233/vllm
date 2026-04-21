from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch
import torch.nn as nn
from sympy import isprime
from tokenizers import Regex, normalizers
from transformers import AutoTokenizer
import vllm._engram_cpu
import concurrent.futures

_engram_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

def engram_forward(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    lookup_table: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    embedding_weight: torch.Tensor,
    value_proj_weight: torch.Tensor,
    value_proj_bias: torch.Tensor,
    key_proj_weight: torch.Tensor,
    key_proj_bias: torch.Tensor,
    norm1_weight: torch.Tensor,
    norm2_weight: torch.Tensor,
    conv_norm_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    pad_id: int,
    max_ngram_size: int,
    n_head_per_ngram: int,
    kernel_size: int,
    dilation: int,
    gate_norm_eps: float,
    conv_norm_eps: float,
    is_vnni: bool,
    silu_activation: bool = True,
) -> torch.Tensor:
    return torch.ops._engram_cpu.engram_forward_cpu(
        hidden_states,
        input_ids,
        lookup_table,
        multipliers,
        vocab_sizes,
        offsets,
        embedding_weight,
        value_proj_weight,
        value_proj_bias,
        key_proj_weight,
        key_proj_bias,
        norm1_weight,
        norm2_weight,
        conv_norm_weight,
        conv_weight,
        pad_id,
        max_ngram_size,
        n_head_per_ngram,
        kernel_size,
        dilation,
        gate_norm_eps,
        conv_norm_eps,
        is_vnni,
        silu_activation,
    )


################################################################################
# Helper Classes ported from Engram Demo logic
################################################################################


@dataclass
class EngramConfig:
    tokenizer_name_or_path: str = "deepseek-ai/DeepSeek-V3"
    engram_vocab_size: List[int] = field(
        default_factory=lambda: [129280 * 5, 129280 * 5]
    )
    max_ngram_size: int = 3
    n_embed_per_ngram: int = 512
    n_head_per_ngram: int = 8
    layer_ids: List[int] = field(default_factory=lambda: [1, 15])
    pad_id: int = 2
    seed: int = 0
    kernel_size: int = 4


@dataclass
class BackBoneConfig:
    hidden_size: int = 7168 # 1024
    hc_mult: int = 4
    vocab_size: int = 129280
    num_layers: int = 61 # 30


class CompressedTokenizer:
    def __init__(self, tokenizer_name_or_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name_or_path, trust_remote_code=True
        )

        SENTINEL = "\uE000"
        self.normalizer = normalizers.Sequence(
            [
                normalizers.NFKC(),
                normalizers.NFD(),
                normalizers.StripAccents(),
                normalizers.Lowercase(),
                normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
                normalizers.Replace(Regex(r"^ $"), SENTINEL),
                normalizers.Strip(),
                normalizers.Replace(SENTINEL, " "),
            ]
        )

        self.lookup_table, self.num_new_token = self._build_lookup_table()

    def __len__(self):
        return self.num_new_token

    def _build_lookup_table(self):
        old2new = {}
        key2new = {}
        new_tokens = []

        vocab_size = len(self.tokenizer)
        for tid in range(vocab_size):
            text = self.tokenizer.decode([tid], skip_special_tokens=False)

            if "\ufffd" in text:
                key = self.tokenizer.convert_ids_to_tokens(tid)
            else:
                norm = self.normalizer.normalize_str(text)
                key = norm if norm else text

            nid = key2new.get(key)
            if nid is None:
                nid = len(new_tokens)
                key2new[key] = nid
                new_tokens.append(key)
            old2new[tid] = nid

        lookup = np.empty(vocab_size, dtype=np.int64)
        for tid in range(vocab_size):
            lookup[tid] = old2new[tid]

        return lookup, len(new_tokens)

    def _compress(self, input_ids):
        arr = np.asarray(input_ids, dtype=np.int64)
        pos_mask = arr >= 0
        out = arr.copy()
        valid_ids = arr[pos_mask]
        out[pos_mask] = self.lookup_table[valid_ids]
        return out

    def __call__(self, input_ids):
        return self._compress(input_ids)


def find_next_prime(start, seen_primes):
    candidate = start + 1
    while True:
        if isprime(candidate) and candidate not in seen_primes:
            return candidate
        candidate += 1


class NgramHashMapping:
    def __init__(
        self,
        engram_cfg: EngramConfig,
    ):
        self.vocab_size_per_ngram = engram_cfg.engram_vocab_size
        self.max_ngram_size = engram_cfg.max_ngram_size
        self.n_embed_per_ngram = engram_cfg.n_embed_per_ngram
        self.n_head_per_ngram = engram_cfg.n_head_per_ngram
        self.pad_id = engram_cfg.pad_id
        self.layer_ids = engram_cfg.layer_ids

        self.compressed_tokenizer = CompressedTokenizer(
            tokenizer_name_or_path=engram_cfg.tokenizer_name_or_path
        )
        self.tokenizer_vocab_size = len(self.compressed_tokenizer)
        if self.pad_id is not None:
            self.pad_id = int(self.compressed_tokenizer.lookup_table[self.pad_id])

        max_long = np.iinfo(np.int64).max
        M_max = int(max_long // self.tokenizer_vocab_size)
        half_bound = max(1, M_max // 2)
        PRIME_1 = 10007

        self.layer_multipliers = {}

        for layer_id in self.layer_ids:
            base_seed = int(engram_cfg.seed + PRIME_1 * int(layer_id))
            g = np.random.default_rng(base_seed)
            r = g.integers(
                low=0, high=half_bound, size=(self.max_ngram_size,), dtype=np.int64
            )
            multipliers = r * 2 + 1
            self.layer_multipliers[layer_id] = multipliers

        self.vocab_size_across_layers = self.calculate_vocab_size_across_layers()

    def calculate_vocab_size_across_layers(self):
        seen_primes = set()
        vocab_size_across_layers = {}

        for layer_id in self.layer_ids:
            all_ngram_vocab_sizes = []
            for ngram in range(2, self.max_ngram_size + 1):
                current_ngram_heads_sizes = []

                vocab_size = self.vocab_size_per_ngram[ngram - 2]
                num_head = self.n_head_per_ngram
                current_prime_search_start = vocab_size - 1

                for _ in range(num_head):
                    found_prime = find_next_prime(
                        current_prime_search_start, seen_primes
                    )
                    seen_primes.add(found_prime)
                    current_ngram_heads_sizes.append(found_prime)
                    current_prime_search_start = found_prime

                all_ngram_vocab_sizes.append(current_ngram_heads_sizes)
            vocab_size_across_layers[layer_id] = all_ngram_vocab_sizes

        return vocab_size_across_layers

    def _get_ngram_hashes(
        self,
        input_ids: np.ndarray,
        layer_id: int,
    ) -> np.ndarray:
        x = np.asarray(input_ids, dtype=np.int64)
        B, T = x.shape

        multipliers = self.layer_multipliers[layer_id]

        def shift_k(k: int) -> np.ndarray:
            if k == 0:
                return x
            shifted = np.pad(
                x, ((0, 0), (k, 0)), mode="constant", constant_values=self.pad_id
            )[:, :T]
            return shifted

        base_shifts = [shift_k(k) for k in range(self.max_ngram_size)]

        all_hashes = []

        for n in range(2, self.max_ngram_size + 1):
            n_gram_index = n - 2
            tokens = base_shifts[:n]
            mix = tokens[0] * multipliers[0]
            for k in range(1, n):
                mix = np.bitwise_xor(mix, tokens[k] * multipliers[k])
            num_heads_for_this_ngram = self.n_head_per_ngram
            head_vocab_sizes = self.vocab_size_across_layers[layer_id][n_gram_index]

            for j in range(num_heads_for_this_ngram):
                mod = int(head_vocab_sizes[j])
                head_hash = mix % mod
                all_hashes.append(head_hash.astype(np.int64, copy=False))

        return np.stack(all_hashes, axis=2)

    def hash(self, input_ids):
        input_ids = self.compressed_tokenizer(input_ids)
        hash_ids_for_all_layers = {}
        for layer_id in self.layer_ids:
            hash_ids_for_all_layers[layer_id] = self._get_ngram_hashes(
                input_ids, layer_id=layer_id
            )
        return hash_ids_for_all_layers


class ShortConv(nn.Module):
    """
    ShortConv structure definition to match demo for weight loading/initialization usage.
    Not used in forward pass of EngramCPU (C++ handles it).
    """

    def __init__(
        self,
        hidden_size: int,
        kernel_size: int = 4,
        dilation: int = 1,
        norm_eps: float = 1e-5,
        hc_mult: int = 4,
        activation: bool = True,
    ):
        super().__init__()
        self.hc_mult = hc_mult
        self.activation = activation

        total_channels = hidden_size * hc_mult
        self.conv = nn.Conv1d(
            in_channels=total_channels,
            out_channels=total_channels,
            kernel_size=kernel_size,
            groups=total_channels,
            bias=False,
            padding=(kernel_size - 1) * dilation,
            dilation=dilation,
        )

        self.norms = nn.ModuleList(
            [nn.RMSNorm(hidden_size, eps=norm_eps) for _ in range(hc_mult)]
        )
        if self.activation:
            self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:  (B,L,HC_MULT,D)
        Output: (B,L,HC_MULT,D)
        """
        B, T, G, C = x.shape

        assert G == self.hc_mult, f"Input groups {G} != hc_mult {self.hc_mult}"

        normed_chunks = []
        for i in range(G):
            chunk = x[:, :, i, :]
            normed_chunks.append(self.norms[i](chunk))

        x_norm = torch.cat(normed_chunks, dim=-1)
        x_bct = x_norm.transpose(1, 2)
        y_bct = self.conv(x_bct)
        y_bct = y_bct[..., :T]

        if self.activation:
            y_bct = self.act_fn(y_bct)
        y = y_bct.transpose(1, 2).view(B, T, G, C).contiguous()

        return y


class MultiHeadEmbedding(nn.Module):
    """
    Container for embedding weights and offset logic.
    """

    def __init__(self, list_of_N: List[int], D: int):
        super().__init__()
        self.num_heads = len(list_of_N)
        self.embedding_dim = D

        offsets = [0]
        for n in list_of_N[:-1]:
            offsets.append(offsets[-1] + n)

        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))

        total_N = sum(list_of_N)
        self.embedding = nn.Embedding(num_embeddings=total_N, embedding_dim=D)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        shifted_input_ids = input_ids + self.offsets
        output = self.embedding(shifted_input_ids)

        return output


################################################################################
# Helper Function for loading / sharing weights if needed
################################################################################
def load_weights_from_demo_engram(engram_cpu: "EngramCPU", engram_py: nn.Module):
    """
    Utility to load weights from the python demo implementation to the cpu plugin implementation.
    Useful for verification and testing.
    """
    engram_cpu.load_state_dict(engram_py.state_dict())


################################################################################
# Main EngramCPU Module
################################################################################

class EngramCPU(nn.Module):
    """
    Standalone CPU Engram implementation using C++ extension for inference.
    Includes initialization logic.
    """

    def __init__(
        self, engram_cfg: EngramConfig, backbone_config: BackBoneConfig, layer_id: int
    ):
        super().__init__()
        self.layer_id = layer_id
        self.backbone_config = backbone_config

        # 1. Initialize logic helpers (tokenizer, hash mapping) - Python side logic
        self.hash_mapping = NgramHashMapping(engram_cfg)

        self.pad_id = int(self.hash_mapping.pad_id)
        self.max_ngram_size = int(self.hash_mapping.max_ngram_size)
        self.n_head_per_ngram = int(self.hash_mapping.n_head_per_ngram)

        # 2. Register buffers for static mappings
        self.register_buffer(
            "lookup_table",
            torch.from_numpy(
                self.hash_mapping.compressed_tokenizer.lookup_table
            ).long(),
        )
        self.register_buffer(
            "multipliers",
            torch.from_numpy(self.hash_mapping.layer_multipliers[self.layer_id]).long(),
        )
        self.register_buffer(
            "vocab_sizes",
            torch.tensor(
                self.hash_mapping.vocab_size_across_layers[self.layer_id],
                dtype=torch.long,
            ),
        )

        # 3. Initialize Weights containers
        # MultiHeadEmbedding
        list_of_N = [
            x
            for y in self.hash_mapping.vocab_size_across_layers[self.layer_id]
            for x in y
        ]
        D_head = engram_cfg.n_embed_per_ngram // engram_cfg.n_head_per_ngram

        self.multi_head_embedding = MultiHeadEmbedding(list_of_N=list_of_N, D=D_head)

        # ShortConv
        self.short_conv = ShortConv(
            hidden_size=backbone_config.hidden_size,
            kernel_size=engram_cfg.kernel_size,
            dilation=engram_cfg.max_ngram_size,
            hc_mult=backbone_config.hc_mult,
            norm_eps=1e-5,  # Matches demo default
        )
        self.kernel_size = engram_cfg.kernel_size
        self.dilation = engram_cfg.max_ngram_size

        # Projections & Norms
        engram_hidden_size = (
            engram_cfg.max_ngram_size - 1
        ) * engram_cfg.n_embed_per_ngram
        self.value_proj = nn.Linear(engram_hidden_size, backbone_config.hidden_size)

        self.key_projs = nn.ModuleList(
            [
                nn.Linear(engram_hidden_size, backbone_config.hidden_size)
                for _ in range(backbone_config.hc_mult)
            ]
        )

        # RMSNorm defaults to 1e-6 in demo
        self.gate_norm_eps = 1e-6
        self.norm1 = nn.ModuleList(
            [
                nn.RMSNorm(backbone_config.hidden_size, eps=self.gate_norm_eps)
                for _ in range(backbone_config.hc_mult)
            ]
        )

        self.norm2 = nn.ModuleList(
            [
                nn.RMSNorm(backbone_config.hidden_size, eps=self.gate_norm_eps)
                for _ in range(backbone_config.hc_mult)
            ]
        )

        # Keep track of ShortConv norm eps
        self.conv_norm_eps = float(self.short_conv.norms[0].eps)
        self.conv_weight_packed = None
        self.is_vnni = False

    def post_process(self, dtype):
        # Prepare Conv Weight (Pack for internal kernel)
        # print(f"self.conv_weight_packed is None: {self.conv_weight_packed is None}")
        print(f"dtype of hidden states: {dtype}")
        if self.conv_weight_packed is None:
            raw_data = self.short_conv.conv.weight.squeeze(1).contiguous()
            if dtype == torch.bfloat16 \
                and hasattr(torch.ops, "_engram_cpu") \
                and hasattr(
                torch.ops._engram_cpu, "causal_conv1d_weight_pack"
            ):
                # prevent double packing for float32
                conv_w = torch.ops._engram_cpu.causal_conv1d_weight_pack(raw_data)
                # print(f"conv_w is none? {conv_w is None}")
                self.conv_weight_packed = conv_w
            else:
                self.conv_weight_packed = raw_data

            # Key Proj
            key_weights = []
            key_biases = []
            for proj in self.key_projs:
                key_weights.append(proj.weight)
                key_biases.append(proj.bias)
            self.key_proj_weight = torch.stack(key_weights, dim=0)
            self.key_proj_bias = torch.stack(key_biases, dim=0)
            if (
                dtype == torch.bfloat16
                and hasattr(torch.ops, "_engram_cpu")
                and hasattr(torch.ops._engram_cpu, "convert_weight_packed")
            ):
                key_proj_weight = self.key_proj_weight.reshape(
                    self.backbone_config.hc_mult * self.backbone_config.hidden_size, -1
                )
                self.key_proj_weight_packed = (
                    torch.ops._engram_cpu.convert_weight_packed(key_proj_weight)
                )
                self.key_proj_bias_reshape = self.key_proj_bias.reshape(
                    self.backbone_config.hc_mult * self.backbone_config.hidden_size
                ).float()
                self.value_proj_bias_float = self.value_proj.bias.float()
                self.value_proj_weight_packed = (
                    torch.ops._engram_cpu.convert_weight_packed(self.value_proj.weight)
                )
                self.is_vnni = True
            else:
                self.key_proj_weight_packed = self.key_proj_weight
                self.key_proj_bias_reshape = self.key_proj_bias
                self.value_proj_weight_packed = self.value_proj.weight
                self.value_proj_bias_float = self.value_proj.bias

            # Norms
            self.norm1_weight = torch.stack([m.weight for m in self.norm1], dim=0)
            self.norm2_weight = torch.stack([m.weight for m in self.norm2], dim=0)

            # Conv Norms
            self.conv_norm_weight = torch.stack(
                [m.weight for m in self.short_conv.norms], dim=0
            )

    def forward(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Input:
            hidden_states: (B, L, HC_MULT, D)
            input_ids: (B, L)
        Output:
            Tensor of same shape as hidden_states
        """

        dtype = hidden_states.dtype
        self.post_process(dtype)  # Ensure conv weights are packed
        assert (
            self.conv_weight_packed is not None
        ), "Causal Conv1D weight packing failed or sgl_kernel not available."

        # In current logic: weight_packed is True only for BF16 optimized path which assumes VNNI packing
        silu_activation = getattr(self.short_conv, "activation", True)
        if silu_activation and hasattr(self.short_conv, "act_fn"):
            assert isinstance(
                self.short_conv.act_fn, nn.SiLU
            ), "Engram kernel only supports SiLU activation."

        print(f"device of hidden_states: {hidden_states.device}, dtype: {hidden_states.dtype}")
        print(f"input_ids device: {input_ids.device}, dtype: {input_ids.dtype}")
        return engram_forward(
            hidden_states=hidden_states,
            input_ids=input_ids,
            lookup_table=self.lookup_table,
            multipliers=self.multipliers,
            vocab_sizes=self.vocab_sizes,
            offsets=self.multi_head_embedding.offsets,
            embedding_weight=self.multi_head_embedding.embedding.weight,
            value_proj_weight=self.value_proj_weight_packed,
            value_proj_bias=self.value_proj_bias_float,
            key_proj_weight=self.key_proj_weight_packed,
            key_proj_bias=self.key_proj_bias_reshape,
            norm1_weight=self.norm1_weight,
            norm2_weight=self.norm2_weight,
            conv_norm_weight=self.conv_norm_weight,
            conv_weight=self.conv_weight_packed,
            pad_id=self.pad_id,
            max_ngram_size=self.max_ngram_size,
            n_head_per_ngram=self.n_head_per_ngram,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            gate_norm_eps=self.gate_norm_eps,
            conv_norm_eps=self.conv_norm_eps,
            is_vnni=self.is_vnni,
            silu_activation=silu_activation,
        )

class AsyncEngramCPU:
    def __init__(self, engram_cpu: EngramCPU):
        self._cpu = engram_cpu

    def launch(self, hidden_states: torch.Tensor, input_ids: torch.Tensor):
        """在 Transformer 层开始前异步提交 Engram CPU 计算"""
        # 必须先 pin_memory / 提前复制，避免 tensor 被修改
        hs_cpu = hidden_states.detach().cpu()
        ids_cpu = input_ids.detach().cpu()
        self._future = _engram_executor.submit(
            self._cpu, hs_cpu, ids_cpu
        )

    def sync(self) -> torch.Tensor:
        """在 merge 点同步取结果"""
        return self._future.result()