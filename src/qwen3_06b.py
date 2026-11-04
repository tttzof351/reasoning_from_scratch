# Copyright (c) Sebastian Raschka
# SPDX-License-Identifier: Apache-2.0
# Architecture and KV cache adapted from:
# https://github.com/rasbt/reasoning-from-scratch/blob/
# a788466dc85cfe8617b6c0b809ed4ab9084485de/reasoning_from_scratch/qwen3.py
# Greedy generation follows generate_text_basic_stream_cache in ch02.py.
# Local additions: loading local assets, generation validation, command-line usage.
# License: ../licenses/reasoning-from-scratch-LICENSE

"""Qwen3-0.6B architecture and local Base-model inference in plain PyTorch.

Run: uv run src/qwen3_06b.py --prompt "The capital of France is" --max-new-tokens 32
Or:  uv run python -m src.qwen3_06b --device cuda

The Base checkpoint continues plain text; no chat/thinking template is applied.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import torch
from torch import nn

if __package__:
    from .tokenizer import Qwen3Tokenizer
else:
    from tokenizer import Qwen3Tokenizer


DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parents[1] / "assets" / "qwen3-0.6B-base.pth"


@dataclass(frozen=True)
class QwenConfig:
    vocab_size: int = 151_936
    context_length: int = 40_960
    emb_dim: int = 1024
    n_heads: int = 16
    n_layers: int = 28
    hidden_dim: int = 3072
    head_dim: int | None = 128
    qk_norm: bool = True
    n_kv_groups: int = 8
    rope_base: float = 1_000_000.0
    dtype: torch.dtype = torch.bfloat16


QWEN_CONFIG_06_B = QwenConfig()
LayerCache = tuple[torch.Tensor, torch.Tensor]  # K/V: [BATCH, KV_HEADS, KV_SEQ, HEAD_DIM]


class Qwen3Model(nn.Module):
    def __init__(self, cfg: QwenConfig) -> None:
        super().__init__()

        # Main model parameters
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.emb_dim, dtype=cfg.dtype)

        self.trf_blocks = nn.ModuleList(  # ModuleList since Sequential can only accept one input, and we need `x, mask, cos, sin`
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.emb_dim)
        self.out_head = nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False, dtype=cfg.dtype)

        # Reusable utilities
        if cfg.head_dim is None:
            head_dim = cfg.emb_dim // cfg.n_heads
        else:
            head_dim = cfg.head_dim
        cos, sin = compute_rope_params(
            head_dim=head_dim, theta_base=cfg.rope_base, context_length=cfg.context_length
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.cfg = cfg
        self.current_pos = 0  # Track current position in KV cache

    def forward(
        self,
        token_ids: torch.Tensor,  # [BATCH, SEQ]
        cache: "KVCache | None" = None,
    ) -> torch.Tensor:  # [BATCH, SEQ, VOCAB]
        # Forward pass
        tok_embeds = self.tok_emb(token_ids)
        x = tok_embeds

        num_tokens = x.shape[1]
        pos_start = self.current_pos if cache is not None else 0
        pos_end = pos_start + num_tokens
        if pos_end > self.cfg.context_length:
            raise ValueError(
                f"Sequence length {pos_end} exceeds the model's context length "
                f"of {self.cfg.context_length} tokens."
            )

        if cache is not None:
            self.current_pos = pos_end
            mask = torch.triu(
                torch.ones(pos_end, pos_end, device=x.device, dtype=torch.bool), diagonal=1
            )[pos_start:pos_end, :pos_end]
        else:
            mask = torch.triu(
                torch.ones(num_tokens, num_tokens, device=x.device, dtype=torch.bool), diagonal=1
            )
        # Prefill (no cache): mask starts as (num_tokens, num_tokens)
        # Cached decoding: mask starts as (num_tokens, prev_k_number_tokens + num_tokens)
        #
        # We add two leading dimensions so the mask becomes
        # (1, 1, num_tokens, num_tokens) during prefill and
        # (1, 1, num_tokens, total_key_tokens) during cached decoding.
        # These extra dimensions let PyTorch broadcast the same mask
        # across all batches and attention heads when applying it to
        # attn_scores of shape (batch, num_heads, num_tokens, total_key_tokens).
        mask = mask[None, None, :, :]  # broadcast mask

        for i, block in enumerate(self.trf_blocks):
            blk_cache = cache.get(i) if cache else None
            x, new_blk_cache = block(
                x, mask=mask, cos=self.cos, sin=self.sin, start_pos=pos_start, cache=blk_cache
            )
            if cache is not None:
                cache.update(i, new_blk_cache)

        x = self.final_norm(x)
        logits = self.out_head(x.to(self.cfg.dtype))
        return logits

    def reset_decode_position(self) -> None:
        self.current_pos = 0


class TransformerBlock(nn.Module):
    def __init__(self, cfg: QwenConfig) -> None:
        super().__init__()
        self.att = GroupedQueryAttention(
            d_in=cfg.emb_dim,
            num_heads=cfg.n_heads,
            head_dim=cfg.head_dim,
            num_kv_groups=cfg.n_kv_groups,
            qk_norm=cfg.qk_norm,
            dtype=cfg.dtype,
        )
        self.ff = FeedForward(cfg)
        self.norm1 = RMSNorm(cfg.emb_dim, eps=1e-6)
        self.norm2 = RMSNorm(cfg.emb_dim, eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,  # [BATCH, SEQ, EMB]
        mask: torch.Tensor,  # [1, 1, SEQ, KV_SEQ], True blocks attention
        cos: torch.Tensor,  # [CONTEXT, HEAD_DIM]
        sin: torch.Tensor,  # [CONTEXT, HEAD_DIM]
        start_pos: int = 0,
        cache: LayerCache | None = None,
    ) -> tuple[torch.Tensor, LayerCache]:  # hidden states [BATCH, SEQ, EMB], new K/V
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x, next_cache = self.att(
            x, mask=mask, cos=cos, sin=sin, start_pos=start_pos, cache=cache
        )  # Shape [batch_size, num_tokens, emb_size]
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed-forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = x + shortcut  # Add the original input back

        return x, next_cache


class FeedForward(nn.Module):
    def __init__(self, cfg: QwenConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.emb_dim, cfg.hidden_dim, dtype=cfg.dtype, bias=False)
        self.fc2 = nn.Linear(cfg.emb_dim, cfg.hidden_dim, dtype=cfg.dtype, bias=False)
        self.fc3 = nn.Linear(cfg.hidden_dim, cfg.emb_dim, dtype=cfg.dtype, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [..., EMB]
        x_fc1 = self.fc1(x)
        x_fc2 = self.fc2(x)
        x = nn.functional.silu(x_fc1) * x_fc2
        return self.fc3(x)


class GroupedQueryAttention(nn.Module):
    def __init__(
        self,
        d_in: int,
        num_heads: int,
        num_kv_groups: int,
        head_dim: int | None = None,
        qk_norm: bool = False,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        assert num_heads % num_kv_groups == 0, "num_heads must be divisible by num_kv_groups"

        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.group_size = num_heads // num_kv_groups

        if head_dim is None:
            assert d_in % num_heads == 0, (
                "`d_in` must be divisible by `num_heads` if `head_dim` is not set"
            )
            head_dim = d_in // num_heads

        self.head_dim = head_dim
        self.d_out = num_heads * head_dim

        self.W_query = nn.Linear(d_in, self.d_out, bias=False, dtype=dtype)
        self.W_key = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)
        self.W_value = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)

        self.out_proj = nn.Linear(self.d_out, d_in, bias=False, dtype=dtype)

        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=1e-6)
            self.k_norm = RMSNorm(head_dim, eps=1e-6)
        else:
            self.q_norm = self.k_norm = None

    def forward(
        self,
        x: torch.Tensor,  # [BATCH, SEQ, EMB]
        mask: torch.Tensor,  # [1, 1, SEQ, KV_SEQ], True blocks attention
        cos: torch.Tensor,  # [CONTEXT, HEAD_DIM]
        sin: torch.Tensor,  # [CONTEXT, HEAD_DIM]
        start_pos: int = 0,
        cache: LayerCache | None = None,
    ) -> tuple[torch.Tensor, LayerCache]:  # hidden states [BATCH, SEQ, EMB], new K/V
        b, num_tokens, _ = x.shape

        # Apply projections
        queries = self.W_query(x)  # (b, num_tokens, num_heads * head_dim)
        keys = self.W_key(x)  # (b, num_tokens, num_kv_groups * head_dim)
        values = self.W_value(x)  # (b, num_tokens, num_kv_groups * head_dim)

        # Reshape to heads / kv-groups
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys_new = keys.view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)
        values_new = values.view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)

        # Optional normalization
        if self.q_norm:
            queries = self.q_norm(queries)
        if self.k_norm:
            keys_new = self.k_norm(keys_new)

        # Apply RoPE
        queries = apply_rope(queries, cos, sin, offset=start_pos)
        keys_new = apply_rope(keys_new, cos, sin, offset=start_pos)

        if cache is not None:
            prev_k, prev_v = cache
            keys = torch.cat([prev_k, keys_new], dim=2)
            values = torch.cat([prev_v, values_new], dim=2)
        else:
            keys, values = keys_new, values_new
        next_cache = (keys, values)

        # Expand K and V to match number of heads
        keys = keys.repeat_interleave(self.group_size, dim=1)
        values = values.repeat_interleave(self.group_size, dim=1)

        # Attention
        attn_scores = queries @ keys.transpose(2, 3)  # [BATCH, HEADS, SEQ, KV_SEQ]
        attn_scores = attn_scores.masked_fill(mask, -torch.inf)
        attn_weights = torch.softmax(attn_scores / self.head_dim**0.5, dim=-1)

        context = (attn_weights @ values).transpose(1, 2).reshape(b, num_tokens, self.d_out)
        return self.out_proj(context), next_cache


# ==============================================================================
# RoPE implementation summary
#
#
# There are two common styles to implement RoPE, which are
# mathematically equivalent;
# they mainly differ in how the rotation matrix pairs dimensions.
#
# 1) Split-halves style (this repo, Hugging Face Transformers):
#
#   For hidden dim d = 4 (example):
#
#       [ x0   x1 | x2   x3 ]
#         │    │    │    │
#         ▼    ▼    ▼    ▼
#        cos  cos  sin  sin
#
#   Rotation matrix:
#
#       [ cosθ0   0    -sinθ0   0   ]
#       [  0    cosθ1    0    -sinθ1]
#       [ sinθ0   0     cosθ0   0   ]
#       [  0    sinθ1    0     cosθ1]
#
#   Here, the embedding dims are split into two halves and then
#   each one is rotated in blocks.
#
#
# 2) Interleaved (even/odd) style (original paper, Llama repo):
#
#   For hidden dim d = 4 (example):
#
#       [ x0   x1   x2   x3 ]
#         │    │    │    │
#         ▼    ▼    ▼    ▼
#        cos  sin  cos  sin
#
#   Rotation matrix:
#
#       [ cosθ0  -sinθ0   0       0    ]
#       [ sinθ0   cosθ0   0       0    ]
#       [  0        0    cosθ1  -sinθ1 ]
#       [  0        0    sinθ1   cosθ1 ]
#
#
#   Here, embedding dims are interleaved as even/odd cosine/sine pairs.
#
# Both layouts encode the same relative positions; the only difference is how
# dimensions are paired.
# ==============================================================================


def compute_rope_params(
    head_dim: int,
    *,
    theta_base: float = 10_000,
    context_length: int = 4096,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:  # cos/sin: [CONTEXT, HEAD_DIM]
    assert head_dim % 2 == 0, "Embedding dimension must be even"

    # Compute the inverse frequencies
    inv_freq = 1.0 / (
        theta_base
        ** (torch.arange(0, head_dim, 2, dtype=dtype)[: (head_dim // 2)].float() / head_dim)
    )

    # Generate position indices
    positions = torch.arange(context_length, dtype=dtype)

    # Compute the angles
    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(
        0
    )  # Shape: (context_length, head_dim // 2)

    # Expand angles to match the head_dim
    angles = torch.cat([angles, angles], dim=1)  # Shape: (context_length, head_dim)

    # Precompute sine and cosine
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos, sin


def apply_rope(
    x: torch.Tensor,  # [BATCH, HEADS, SEQ, HEAD_DIM]
    cos: torch.Tensor,  # [CONTEXT, HEAD_DIM]
    sin: torch.Tensor,  # [CONTEXT, HEAD_DIM]
    offset: int = 0,
) -> torch.Tensor:  # [BATCH, HEADS, SEQ, HEAD_DIM]
    # x: (batch_size, num_heads, seq_len, head_dim)
    batch_size, num_heads, seq_len, head_dim = x.shape
    assert head_dim % 2 == 0, "Head dimension must be even"

    # Split x into first half and second half
    x1 = x[..., : head_dim // 2]  # First half
    x2 = x[..., head_dim // 2 :]  # Second half

    # Adjust sin and cos shapes
    cos = (
        cos[offset : offset + seq_len, :].unsqueeze(0).unsqueeze(0)
    )  # Shape: (1, 1, seq_len, head_dim)
    sin = sin[offset : offset + seq_len, :].unsqueeze(0).unsqueeze(0)

    # Apply the rotary transformation
    rotated = torch.cat((-x2, x1), dim=-1)
    x_rotated = (x * cos) + (rotated * sin)

    # It's ok to use lower-precision after applying cos and sin rotation
    return x_rotated.to(dtype=x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, emb_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [..., DIM]
        input_dtype = x.dtype

        x = x.to(torch.float32)

        variance = x.pow(2).mean(dim=-1, keepdim=True)
        norm_x = x * torch.rsqrt(variance + self.eps)
        norm_x = norm_x * self.scale

        return norm_x.to(input_dtype)


class KVCache:
    def __init__(self, n_layers: int) -> None:
        self.cache: list[LayerCache | None] = [None] * n_layers

    def get(self, layer_idx: int) -> LayerCache | None:
        return self.cache[layer_idx]

    def update(self, layer_idx: int, value: LayerCache) -> None:
        self.cache[layer_idx] = value


def get_device() -> torch.device:
    """Prefer CUDA, then Apple Silicon, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(
    weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
    device: str | torch.device | None = None,
) -> Qwen3Model:
    """Load the author's .pth state dict; no downloads or Transformers needed."""
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Weights not found: {weights_path}. Run: uv run src/download_qwen3_06b_base.py"
        )
    device = get_device() if device is None else torch.device(device)
    model = Qwen3Model(QWEN_CONFIG_06_B)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


@dataclass
class GenerationResult:
    token_ids: list[int]  # Continuation without EOS, suitable for decoding.
    stop_reason: str  # "eos" or "max_new_tokens"
    generated_tokens: int  # Includes EOS when it was generated.


@torch.inference_mode()
def generate_greedy(
    model: Qwen3Model,
    token_ids: list[int],  # [PROMPT_SEQ]
    *,
    max_new_tokens: int = 128,
    eos_token_id: int | None = None,
) -> GenerationResult:
    """Greedy generation for one prompt; return only the new IDs, excluding EOS.

    Process the full prompt once (prefill), then feed one token at a time,
    reusing each layer's cached keys and values. Reset the cache for every call.
    """
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if not token_ids:
        raise ValueError("The prompt must contain at least one token")
    if len(token_ids) + max(0, max_new_tokens - 1) > model.cfg.context_length:
        raise ValueError("Prompt and generation exceed the model's context limit")

    model.eval()
    model.reset_decode_position()
    if max_new_tokens == 0:
        result = GenerationResult(token_ids=[], stop_reason="max_new_tokens", generated_tokens=0)
        return result

    device = next(model.parameters()).device
    inputs = torch.tensor([token_ids], dtype=torch.long, device=device)
    cache = KVCache(model.cfg.n_layers)
    logits = model(inputs, cache=cache)[:, -1]
    generated = []
    stop_reason = "max_new_tokens"
    generated_tokens = 0

    for step in range(max_new_tokens):
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
        token_id = next_token.item()
        generated_tokens += 1
        if token_id == eos_token_id:
            stop_reason = "eos"
            break
        generated.append(token_id)
        if step + 1 < max_new_tokens:
            logits = model(next_token, cache=cache)[:, -1]
    result = GenerationResult(
        token_ids=generated, stop_reason=stop_reason, generated_tokens=generated_tokens
    )
    return result


def synchronize_device(device: torch.device) -> None:
    """Finish pending GPU work before reading wall-clock timings."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--device", default=None, help="cpu, cuda, cuda:0, or mps; auto-detected by default"
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    args = parser.parse_args()

    tokenizer = Qwen3Tokenizer()
    token_ids = tokenizer.encode(args.prompt)
    if not token_ids:
        parser.error("--prompt must contain at least one token")
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be nonnegative")
    if len(token_ids) + max(0, args.max_new_tokens - 1) > QWEN_CONFIG_06_B.context_length:
        parser.error("Prompt and generation exceed the model's context limit")

    model = load_model(weights_path=args.weights, device=args.device)
    device = next(model.parameters()).device
    print(f"Device: {device}")
    print(f"Prompt: {args.prompt!r}")
    synchronize_device(device)
    start = time.perf_counter()
    result = generate_greedy(
        model,
        token_ids,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
    )
    synchronize_device(device)
    elapsed = time.perf_counter() - start
    print(f"\nContinuation ({len(result.token_ids)} tokens):")
    print(tokenizer.decode(result.token_ids))

    print("\nGeneration metadata:")
    if result.stop_reason == "eos":
        print(f"Stop reason: eos ({tokenizer.eos_token!r}, ID {tokenizer.eos_token_id})")
    else:
        print(f"Stop reason: max_new_tokens (limit {args.max_new_tokens})")
    print(f"Prompt tokens: {len(token_ids)}")
    print(f"Generated tokens (including EOS): {result.generated_tokens}")
    print(f"Output tokens (excluding EOS): {len(result.token_ids)}")
    print(f"Generation time (including prefill, excluding model loading): {elapsed:.3f} s")
    rate = result.generated_tokens / elapsed if elapsed > 0 else 0.0
    print(f"Generation speed (including prefill): {rate:.2f} tokens/s")


if __name__ == "__main__":
    main()
