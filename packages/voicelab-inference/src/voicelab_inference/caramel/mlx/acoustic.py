"""Encode patches and estimate the flow velocity for each speech frame."""
# Adapted from Cloudy's Caramel-2 for Voice Lab. See NOTICE and LICENSE.

import math
from typing import override

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from numpy.typing import NDArray

from voicelab_inference.caramel.mlx.config import Config
from voicelab_inference.caramel.mlx.transformer import RotaryTable, TransformerStack


class BottleneckQuantizer(nn.Module):
    def __init__(self, dim: int, latent_dim: int, scale: int) -> None:
        super().__init__()
        self.scale = float(scale)
        self.in_proj = nn.Linear(dim, latent_dim, bias=True)
        self.out_proj = nn.Linear(latent_dim, dim, bias=True)

    @override
    def __call__(self, x: mx.array) -> mx.array:
        h = mx.tanh(self.in_proj(x))
        return self.out_proj(mx.round(h * self.scale) / self.scale)


class PatchEncoder(nn.Module):
    def __init__(self, cfg: Config, rope: RotaryTable) -> None:
        super().__init__()
        hidden = cfg.encoder.hidden_size
        self.special_token = mx.zeros((1, 1, 1, hidden), dtype=mx.bfloat16)
        self.in_proj = nn.Linear(cfg.feat_dim, hidden, bias=True)
        self.encoder = TransformerStack(cfg.encoder, cfg.backbone, rope)

    @override
    def __call__(self, x: mx.array) -> mx.array:
        batch, frames, size, _ = x.shape
        h = self.in_proj(x)
        cls = mx.broadcast_to(
            self.special_token.astype(h.dtype), (batch, frames, 1, h.shape[-1])
        )
        out, _ = self.encoder(
            mx.concatenate([cls, h], axis=2).reshape(
                batch * frames, size + 1, h.shape[-1]
            )
        )
        return out[:, 0, :].reshape(batch, frames, -1)


class TimeMLP(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=True)
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    @override
    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_2(nn.silu(self.linear_1(x)))


class FlowEstimator(nn.Module):
    def __init__(self, cfg: Config, rope: RotaryTable) -> None:
        super().__init__()
        self.hidden = cfg.flow.hidden_size
        self.in_proj = nn.Linear(cfg.feat_dim, self.hidden)
        self.cond_proj = nn.Linear(cfg.feat_dim, self.hidden)
        self.out_proj = nn.Linear(self.hidden, cfg.feat_dim)
        self.time_mlp = TimeMLP(self.hidden)
        self.delta_time_mlp = TimeMLP(self.hidden)
        self.decoder = TransformerStack(cfg.flow, cfg.backbone, rope)

    def _sin_emb(self, val: float) -> mx.array:
        half = self.hidden // 2
        freq = np.exp(
            np.arange(half, dtype=np.float32) * -(math.log(10000.0) / (half - 1))
        )
        ang = 1000.0 * float(val) * freq
        return mx.array(
            np.concatenate([np.sin(ang), np.cos(ang)])[None, :], dtype=mx.bfloat16
        )

    def time_table(self, t_span: NDArray[np.float32]) -> mx.array:
        dt0 = self.delta_time_mlp(self._sin_emb(0.0))
        table = mx.stack(
            [self.time_mlp(self._sin_emb(float(t))) + dt0 for t in t_span[:-1]], axis=0
        )[:, :, None, :]
        mx.eval(table)
        return table

    def velocity(
        self, x: mx.array, both_mu: mx.array, t_emb: mx.array, both_cond: mx.array
    ) -> mx.array:
        xp = self.in_proj(x)
        seq = mx.concatenate(
            [
                both_mu,
                mx.broadcast_to(t_emb, (both_mu.shape[0], 1, self.hidden)),
                both_cond,
                mx.concatenate([xp, xp], axis=0),
            ],
            axis=1,
        )
        hidden, _ = self.decoder(seq)
        return self.out_proj(hidden[:, both_cond.shape[1] + both_mu.shape[1] + 1 :, :])


class AcousticModel(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        b = cfg.backbone
        lm_rope = RotaryTable(b, cfg.max_length)
        local_rope = RotaryTable(b, 64)
        self.base_lm = TransformerStack(b, b, lm_rope, embed=True)
        self.residual_lm = TransformerStack(
            b, b, None if b.residual_no_rope else lm_rope, layers=b.residual_layers
        )
        self.feat_encoder = PatchEncoder(cfg, local_rope)
        self.estimator = FlowEstimator(cfg, local_rope)
        self.fsq_layer = BottleneckQuantizer(b.hidden_size, cfg.fsq_dim, cfg.fsq_scale)
        self.enc_to_lm_proj = nn.Linear(cfg.encoder.hidden_size, b.hidden_size)
        self.lm_to_dit_proj = nn.Linear(b.hidden_size, cfg.flow.hidden_size)
        self.res_to_dit_proj = nn.Linear(b.hidden_size, cfg.flow.hidden_size)
        self.fusion_concat_proj = nn.Linear(b.hidden_size * 2, b.hidden_size)
        self.stop_proj = nn.Linear(b.hidden_size, b.hidden_size)
        self.stop_head = nn.Linear(b.hidden_size, 2, bias=False)

    def advance(
        self, hidden: mx.array, patch: mx.array, pos: mx.array, *caches: mx.array
    ) -> tuple[mx.array, ...]:
        """Feed back a patch and return the stop signal and updated caches."""
        stop = mx.argmax(self.stop_head(nn.silu(self.stop_proj(hidden))), axis=-1)
        embedding = self.enc_to_lm_proj(self.feat_encoder(patch[:, None, :, :]))
        slots = mx.arange(caches[0].shape[2], dtype=mx.int32)
        mask = mx.where(
            slots <= pos,
            mx.array(0.0, dtype=mx.bfloat16),
            mx.array(-1e9, dtype=mx.bfloat16),
        )[None, None, None, :]
        split = 2 * len(self.base_lm.layers)
        base, base_cache = self.base_lm.step(embedding, caches[:split], pos, mask)
        quantized = self.fsq_layer(base)
        fused = self.fusion_concat_proj(mx.concatenate([quantized, embedding], axis=-1))
        residual, residual_cache = self.residual_lm.step(
            fused, caches[split:], pos, mask
        )
        return stop, quantized[:, 0, :], residual[:, 0, :], *base_cache, *residual_cache
