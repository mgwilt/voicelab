"""Grouped attention for cached voice prefixes, text and generated patches."""
# Adapted from Cloudy's Caramel-2 for Voice Lab. See NOTICE and LICENSE.

import math
from typing import override

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from voicelab_inference.caramel.mlx.config import Backbone, Stack

type Pair = tuple[mx.array, mx.array]


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_rope(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array) -> Pair:
    dtype = q.dtype
    qf, kf = q.astype(mx.float32), k.astype(mx.float32)
    return ((qf * cos) + (_rotate_half(qf) * sin)).astype(dtype), (
        (kf * cos) + (_rotate_half(kf) * sin)
    ).astype(dtype)


class RotaryTable:
    def __init__(self, config: Backbone, length: int) -> None:
        scale = config.max_pos / config.rope_orig_max_pos
        factor = math.sqrt(1.0 + math.log(scale) / math.log(config.rope_orig_max_pos))
        exponents = np.arange(0, config.head_dim, 2, dtype=np.float32) / config.head_dim
        inv_freq = 1.0 / (config.rope_theta**exponents)
        ext = np.array(
            config.rope_long_factor if scale > 1 else config.rope_short_factor,
            dtype=np.float32,
        )
        freqs = np.outer(np.arange(length, dtype=np.float32), 1.0 / ext) * inv_freq
        angles = np.concatenate([freqs, freqs], axis=-1)
        self.cos = mx.array(np.cos(angles) * factor, dtype=mx.float32)
        self.sin = mx.array(np.sin(angles) * factor, dtype=mx.float32)

    def slice(self, length: int, offset: int = 0) -> Pair:
        return self.cos[offset : offset + length], self.sin[offset : offset + length]

    def at(self, pos: mx.array) -> Pair:
        return self.cos[pos][None, None, None, :], self.sin[pos][None, None, None, :]


class Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_dim = heads * head_dim
        self.kv_dim = kv_heads * head_dim
        self.scale = head_dim**-0.5
        self.qkv_proj = nn.Linear(hidden, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, hidden, bias=False)

    @override
    def __call__(
        self,
        x: mx.array,
        rope: Pair | None,
        cache: Pair | None,
        mask: str | mx.array | None,
        position: mx.array | None,
    ) -> tuple[mx.array, Pair]:
        batch, length, _ = x.shape
        q, k, v = mx.split(
            self.qkv_proj(x), [self.q_dim, self.q_dim + self.kv_dim], axis=-1
        )
        q = q.reshape(batch, length, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch, length, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch, length, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        if cache is not None:
            if position is None:
                k = mx.concatenate([cache[0], k], axis=2)
                v = mx.concatenate([cache[1], v], axis=2)
            else:
                slots = mx.arange(cache[0].shape[2], dtype=mx.int32)[
                    None, None, :, None
                ]
                k = mx.where(slots == position, k, cache[0])
                v = mx.where(slots == position, v, cache[1])
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(
            out.transpose(0, 2, 1, 3).reshape(batch, length, self.q_dim)
        ), (k, v)


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.intermediate = intermediate
        self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    @override
    def __call__(self, x: mx.array) -> mx.array:
        g, u = mx.split(self.gate_up_proj(x), [self.intermediate], axis=-1)
        return self.down_proj(nn.silu(g) * u)


class TransformerBlock(nn.Module):
    def __init__(self, stack: Stack, backbone: Backbone) -> None:
        super().__init__()
        self.self_attn = Attention(
            stack.hidden_size, stack.num_heads, backbone.num_kv_heads, stack.head_dim
        )
        self.mlp = SwiGLU(stack.hidden_size, stack.intermediate_size)
        self.input_layernorm = nn.RMSNorm(stack.hidden_size, eps=backbone.rms_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            stack.hidden_size, eps=backbone.rms_eps
        )

    @override
    def __call__(
        self,
        x: mx.array,
        rope: Pair | None,
        cache: Pair | None,
        mask: str | mx.array | None,
        position: mx.array | None,
    ) -> tuple[mx.array, Pair]:
        h, kv = self.self_attn(self.input_layernorm(x), rope, cache, mask, position)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kv


class TransformerStack(nn.Module):
    def __init__(
        self,
        stack: Stack,
        backbone: Backbone,
        rope: RotaryTable | None,
        *,
        layers: int | None = None,
        embed: bool = False,
    ) -> None:
        super().__init__()
        if embed:
            self.embed_tokens = nn.Embedding(backbone.vocab_size, stack.hidden_size)
        self.layers = [
            TransformerBlock(stack, backbone) for _ in range(layers or stack.num_layers)
        ]
        self.norm = nn.RMSNorm(stack.hidden_size, eps=backbone.rms_eps)
        self._rope = rope

    def _normalize(self, x: mx.array) -> mx.array:
        result = self.norm(x)
        if not isinstance(result, mx.array):
            raise TypeError("MLX layer normalization must return an array")
        return result

    @override
    def __call__(
        self, x: mx.array, prefix: Pair | None = None
    ) -> tuple[mx.array, list[Pair]]:
        """Noncausal local layers or causal text prefill over a preset prefix."""
        offset = prefix[0].shape[3] if prefix is not None else 0
        rope = self._rope.slice(x.shape[1], offset) if self._rope is not None else None
        mask = "causal" if prefix is not None else None
        updated: list[Pair] = []
        for i, layer in enumerate(self.layers):
            cache = (prefix[0][i], prefix[1][i]) if prefix is not None else None
            x, kv = layer(x, rope, cache, mask, None)
            updated.append(kv)
        return self._normalize(x), updated

    def step(
        self, x: mx.array, caches: tuple[mx.array, ...], pos: mx.array, mask: mx.array
    ) -> tuple[mx.array, tuple[mx.array, ...]]:
        rope = self._rope.at(pos) if self._rope is not None else None
        updated: list[mx.array] = []
        for i, layer in enumerate(self.layers):
            cache = (caches[2 * i], caches[2 * i + 1])
            x, kv = layer(x, rope, cache, mask, pos)
            updated.extend(kv)
        return self._normalize(x), tuple(updated)
