"""Decode latent patches into contiguous 48 kHz mono audio."""
# Adapted from Cloudy's Caramel-2 for Voice Lab. See NOTICE and LICENSE.

from pathlib import Path

import mlx.core as mx
import numpy as np

from voicelab_inference.caramel.mlx.contracts import Audio
from voicelab_inference.caramel.mlx.weights import tensors


def _snake(x: mx.array, a: mx.array) -> mx.array:
    s = mx.sin(a * x)
    return x + (1.0 / (a + 1e-9)) * (s * s)


class Vocoder:
    def __init__(self, path: Path, rates: tuple[int, ...]) -> None:
        self._weights = tensors(path, mx.float32)
        self._rates = rates
        mx.eval(*self._weights.values())

    def close(self) -> None:
        self._weights.clear()

    def decode(
        self, latents: mx.array, history: dict[str, mx.array] | None = None
    ) -> Audio:
        """Only a stream carries convolution inputs and upsampling tails forward."""
        weights = self._weights

        def causal(
            key: str,
            x: mx.array,
            weight: mx.array,
            bias: mx.array,
            *,
            groups: int = 1,
            dilation: int = 1,
        ) -> mx.array:
            pad = (weight.shape[1] - 1) * dilation
            if history is not None and key in history:
                x = mx.concatenate([history[key], x], axis=1)
            else:
                x = mx.pad(x, [(0, 0), (pad, 0), (0, 0)])
            if history is not None:
                history[key] = x[:, -pad:, :]
            return mx.conv1d(x, weight, dilation=dilation, groups=groups) + bias

        x = causal(
            "in",
            latents.astype(mx.float32),
            weights["in0.w"],
            weights["in0.b"],
            groups=weights["in0.w"].shape[0],
        )
        x = mx.conv1d(x, weights["in1.w"]) + weights["in1.b"]
        for i, stride in enumerate(self._rates):
            block = f"b{i}"
            x = _snake(
                x * weights[f"{block}.sr_scale"] + weights[f"{block}.sr_bias"],
                weights[f"{block}.up_a"],
            )
            x = mx.conv_transpose1d(x, weights[f"{block}.up_w"], stride=stride)
            # One stride overlaps the next chunk, before bias and nonlinear layers.
            tail = x[:, -stride:, :]
            x = x[:, :-stride, :]
            if history is not None:
                if block in history:
                    x = mx.concatenate(
                        [x[:, :stride, :] + history[block], x[:, stride:, :]], axis=1
                    )
                history[block] = tail
            x = x + weights[f"{block}.up_b"]
            for j, dilation in enumerate((1, 3, 9)):
                unit = f"{block}.r{j}"
                weight = weights[f"{unit}.w1"]
                y = causal(
                    unit,
                    _snake(x, weights[f"{unit}.a0"]),
                    weight,
                    weights[f"{unit}.b1"],
                    groups=weight.shape[0],
                    dilation=dilation,
                )
                y = _snake(y, weights[f"{unit}.a2"])
                x = x + (mx.conv1d(y, weights[f"{unit}.w3"]) + weights[f"{unit}.b3"])
            if history is None:
                mx.eval(x)
        x = mx.tanh(
            causal(
                "out", _snake(x, weights["out.a"]), weights["out.w"], weights["out.b"]
            )
        )
        mx.eval(x, history or {})
        return np.array(x[0, :, 0], dtype=np.float32)
