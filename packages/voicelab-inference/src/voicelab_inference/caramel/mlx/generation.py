"""One batched autoregressive loop for a live take or a ranked set of takes."""
# Adapted from Cloudy's Caramel-2 for Voice Lab. See NOTICE and LICENSE.

import math
from collections.abc import Generator
from dataclasses import dataclass
from statistics import median

import mlx.core as mx
import numpy as np

from voicelab_inference.caramel.mlx.acoustic import AcousticModel, FlowEstimator
from voicelab_inference.caramel.mlx.config import Config
from voicelab_inference.caramel.mlx.contracts import Cancelled, check_cancelled
from voicelab_inference.caramel.mlx.prompt import Prompt
from voicelab_inference.caramel.mlx.weights import VoicePrefix
from voicelab_models.caramel.model import Request, Schedule

SCHEDULES: dict[Schedule, tuple[str, float, float]] = {
    "cosine125_180": ("cosine", 1.25, 1.80),
    "cosine130_185": ("cosine", 1.30, 1.85),
    "linear120_185": ("linear", 1.20, 1.85),
    "flat125": ("flat", 1.25, 1.25),
}


@dataclass(frozen=True)
class Frame:
    patches: mx.array
    stops: tuple[bool, ...]


def _schedule(
    estimator: FlowEstimator, n_steps: int, name: Schedule
) -> tuple[mx.array, mx.array, mx.array, int]:
    kind, lo, hi = SCHEDULES[name]
    t = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float32)
    t = t + (np.cos(math.pi / 2.0 * t) - 1.0 + t)
    zero = max(1, int((n_steps + 1) * 0.04))
    w = [0.0] * zero
    for i in range(n_steps - zero):
        u = i / max(1, n_steps - zero - 1)
        if kind == "cosine":
            u = (1.0 - math.cos(math.pi * u)) / 2.0
        elif kind == "flat":
            u = 0.0
        w.append(lo + (hi - lo) * u)
    deltas = mx.array(t[:-1] - t[1:], dtype=mx.float32)
    weights = mx.array(w, dtype=mx.float32)
    times = estimator.time_table(t)
    mx.eval(deltas, weights, times)
    return deltas, weights, times, zero


def _noise(request: Request, prompt: Prompt, config: Config) -> mx.array:
    # Reproduce the first draw after seed() without reseeding the host process.
    seeds = range(request.seed, request.seed + request.best_of)
    shape = (prompt.noise_length, 1, config.patch_size, config.feat_dim)
    samples = [
        mx.random.normal(
            shape, dtype=mx.bfloat16, key=mx.random.split(mx.random.key(seed))[1]
        )
        for seed in seeds
    ]
    return mx.concatenate(samples, axis=1) if len(samples) > 1 else samples[0]


def _prefill(
    model: AcousticModel, prompt: Prompt, voice: VoicePrefix, batch: int
) -> tuple[mx.array, mx.array, tuple[mx.array, ...]]:
    tokens = mx.array([prompt.tokens], dtype=mx.int32)
    hidden, base_cache = model.base_lm(model.base_lm.embed_tokens(tokens), voice.base)
    fused = model.fusion_concat_proj(
        mx.concatenate([hidden, mx.zeros_like(hidden)], axis=-1)
    )
    residual, residual_cache = model.residual_lm(fused, voice.residual)

    def expand(value: mx.array) -> mx.array:
        return mx.repeat(value, batch, axis=0) if batch > 1 else value

    pad = prompt.cache_length - prompt.length
    caches = tuple(
        expand(mx.pad(value, [(0, 0), (0, 0), (0, pad), (0, 0)]))
        for pair in (*base_cache, *residual_cache)
        for value in pair
    )
    return expand(hidden[:, -1, :]), expand(residual[:, -1, :]), caches


class PatchGenerator:
    def __init__(self, model: AcousticModel, config: Config) -> None:
        self.model = model
        self.config = config
        estimator = model.estimator

        def flow(
            x: mx.array,
            mu: mx.array,
            time: mx.array,
            condition: mx.array,
            weight: mx.array,
            delta: mx.array,
        ) -> mx.array:
            velocity = estimator.velocity(x, mu, time, condition)
            batch = x.shape[0]
            positive, negative = velocity[:batch], velocity[batch:]
            pos = positive.astype(mx.float32).reshape(batch, -1)
            neg = negative.astype(mx.float32).reshape(batch, -1)
            scale = mx.sum(pos * neg, axis=1, keepdims=True) / (
                mx.sum(neg * neg, axis=1, keepdims=True) + 1e-8
            )
            base = negative * scale.reshape(batch, 1, 1).astype(positive.dtype)
            guided = base + (weight * (positive - base).astype(mx.float32)).astype(
                positive.dtype
            )
            return x - delta.astype(x.dtype) * guided

        self._flow = mx.compile(flow)
        self._advance = mx.compile(model.advance)

    def frames(
        self, request: Request, prompt: Prompt, voice: VoicePrefix, cancelled: Cancelled
    ) -> Generator[Frame]:
        model = self.model
        batch = request.best_of
        hidden, residual, caches = _prefill(model, prompt, voice, batch)
        previous = mx.zeros(
            (batch, self.config.patch_size, self.config.feat_dim), dtype=mx.bfloat16
        )
        deltas, weights, times, first = _schedule(
            model.estimator, request.steps, request.schedule
        )
        noise = _noise(request, prompt, self.config)
        mx.eval(hidden, residual, previous, noise, *caches)
        finished: dict[int, int] = {}
        for index in range(min(request.max_frames, prompt.noise_length)):
            check_cancelled(cancelled)
            mu = mx.concatenate(
                [model.lm_to_dit_proj(hidden), model.res_to_dit_proj(residual)], axis=-1
            ).reshape(batch, 2, -1)
            guidance = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
            condition = model.estimator.cond_proj(previous)
            both = mx.concatenate([condition, condition], axis=0)
            patch = noise[index]
            for step in range(first, request.steps):
                patch = self._flow(
                    patch, guidance, times[step], both, weights[step], deltas[step]
                )
            position = mx.array(prompt.length + index, dtype=mx.int32)
            result = self._advance(hidden, patch, position, *caches)
            stop, hidden, residual, caches = result[0], result[1], result[2], result[3:]
            previous = patch
            mx.eval(stop, patch, hidden, residual, *caches)
            if index > 2:
                for take in range(batch):
                    if stop[take].item() == 1:
                        finished.setdefault(take, index + 1)
            yield Frame(patch, tuple(k in finished for k in range(batch)))
            if len(finished) == batch:
                break
            # Once half the takes finish, bound runaway candidates by the median.
            if (
                len(finished) * 2 >= batch
                and index + 1 >= int(median(finished.values()) * 1.35) + 4
            ):
                break
