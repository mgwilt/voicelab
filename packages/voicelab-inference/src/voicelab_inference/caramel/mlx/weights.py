"""Load only tensor data from a fixed revision and fuse paired projections."""
# Adapted from Cloudy's Caramel-2 for Voice Lab. See NOTICE and LICENSE.

from dataclasses import dataclass
from pathlib import Path
from typing import get_args

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from numpy.typing import NDArray

from voicelab_models.caramel.model import MODEL_ID, MODEL_REVISION, Voice


def checkpoint() -> Path:
    return Path(
        snapshot_download(
            MODEL_ID,
            revision=MODEL_REVISION,
            allow_patterns=[
                "config.json",
                "tokenizer.json",
                "voices.safetensors",
                "model.safetensors",
                "vocoder.safetensors",
            ],
        )
    )


def tensors(path: Path, dtype: mx.Dtype) -> dict[str, mx.array]:
    raw = mx.load(path)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected named tensors in {path.name}")
    return {key: tensor.astype(dtype) for key, tensor in raw.items()}


@dataclass(frozen=True)
class VoicePrefix:
    base: tuple[mx.array, mx.array]
    residual: tuple[mx.array, mx.array]
    vector: NDArray[np.float32]

    @property
    def length(self) -> int:
        return self.base[0].shape[3]


def load_voices(path: Path) -> dict[Voice, VoicePrefix]:
    raw = mx.load(path)
    if not isinstance(raw, dict):
        raise ValueError("Expected named Caramel voice tensors")

    def pair(name: Voice, stack: str, layers: int) -> tuple[mx.array, mx.array]:
        k, v = raw[f"{name}.{stack}k"], raw[f"{name}.{stack}v"]
        if (
            k.ndim != 5
            or k.shape != v.shape
            or k.shape[3] < 1
            or k.shape != (layers, 1, 2, k.shape[3], 128)
        ):
            raise ValueError(f"Invalid {name} voice cache")
        return k.astype(mx.bfloat16), v.astype(mx.bfloat16)

    result: dict[Voice, VoicePrefix] = {}
    for name in get_args(Voice):
        voice = VoicePrefix(
            pair(name, "b", 14),
            pair(name, "r", 4),
            np.array(raw[f"{name}.vec"], dtype=np.float32),
        )
        if (
            voice.residual[0].shape[3] != voice.length
            or voice.vector.shape != (64,)
            or not np.isfinite(voice.vector).all()
        ):
            raise ValueError(f"Invalid {name} voice prefix")
        mx.eval(*voice.base, *voice.residual)
        result[name] = voice
    return result


def acoustic_weights(path: Path) -> list[tuple[str, mx.array]]:
    weights = {
        key.removeprefix("feat_decoder."): value
        for key, value in tensors(path, mx.bfloat16).items()
    }
    for key in tuple(weights):
        if key.endswith(".self_attn.q_proj.weight"):
            prefix = key.removesuffix("q_proj.weight")
            names = ("q", "k", "v")
            fused = "qkv"
        elif key.endswith(".mlp.gate_proj.weight"):
            prefix = key.removesuffix("gate_proj.weight")
            names = ("gate", "up")
            fused = "gate_up"
        else:
            continue
        weights[f"{prefix}{fused}_proj.weight"] = mx.concatenate(
            [weights.pop(f"{prefix}{name}_proj.weight") for name in names], axis=0
        )
    return list(weights.items())
