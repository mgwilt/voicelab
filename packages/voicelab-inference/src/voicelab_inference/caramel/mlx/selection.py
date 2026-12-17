"""Rank complete takes using the released acoustic and duration scores."""
# Adapted from Cloudy's Caramel-2 for Voice Lab. See NOTICE and LICENSE.

import math
from dataclasses import dataclass
from statistics import median

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from voicelab_inference.caramel.mlx.contracts import Audio
from voicelab_models.caramel.model import SAMPLE_RATE

_WINDOW = int(0.030 * SAMPLE_RATE)
_HOP = int(0.010 * SAMPLE_RATE)


@dataclass(frozen=True)
class Take:
    patches: NDArray[np.float32]
    audio: Audio
    stopped: bool

    @property
    def duration(self) -> float:
        return len(self.audio) / SAMPLE_RATE


def _frames(audio: Audio, low: float) -> NDArray[np.float32]:
    sos = signal.butter(
        3, [low, 3400.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"
    )
    band = np.asarray(signal.sosfilt(sos, audio), dtype=np.float32)
    return np.lib.stride_tricks.sliding_window_view(band, _WINDOW)[::_HOP]


def _clarity(audio: Audio) -> float:
    frames = _frames(audio, 80.0)
    levels = np.sqrt(np.mean(frames * frames, axis=1))
    threshold = max(0.012, 0.25 * (float(np.percentile(levels, 90)) + 1e-8))
    voiced = frames[levels > threshold]
    if len(voiced) < 4:
        return -2.2
    centered = voiced - voiced.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centered, n=4096, axis=1)
    power = spectrum.real * spectrum.real + spectrum.imag * spectrum.imag
    correlation = np.fft.irfft(power, n=4096, axis=1)
    low, high = SAMPLE_RATE // 400, SAMPLE_RATE // 65
    window = correlation[:, low:high] / (correlation[:, :1] + 1e-8)
    harmonicity = float(np.median(window.max(axis=1)))
    fry = float(np.mean(window.argmax(axis=1) + low > SAMPLE_RATE // 79))
    return 2.6 * harmonicity - 2.2 * fry


def _bleed(audio: Audio) -> float:
    frames = _frames(audio, 150.0)
    levels = np.sqrt(np.mean(frames * frames, axis=1))
    inner = levels[15:-15] if len(levels) > 40 else levels
    loud = float(np.percentile(inner, 90)) + 1e-8
    quiet = inner[inner <= np.percentile(inner, 35)]
    return (
        max(0.0, float(np.percentile(quiet, 75)) / loud - 0.03) if len(quiet) else 0.0
    )


def _similarity(take: Take, voice: NDArray[np.float32]) -> float:
    flat = take.patches.reshape(-1, take.patches.shape[-1])
    norms = np.linalg.norm(flat, axis=1)
    active = flat[norms >= np.percentile(norms, 25)] if len(flat) > 4 else flat
    vector = active.mean(axis=0)
    return float(np.dot(vector, voice) / (np.linalg.norm(vector) + 1e-8))


def select(takes: list[Take], reference: NDArray[np.float32]) -> Take:
    if len(takes) == 1:
        return takes[0]
    durations = [take.duration for take in takes if take.stopped]
    typical = median(durations or [take.duration for take in takes])
    voice = reference / (np.linalg.norm(reference) + 1e-8)

    def score(take: Take) -> float:
        if len(take.audio) < _WINDOW * 4:
            return -math.inf
        deviation = abs(take.duration - typical) / max(typical, 1.0)
        return (
            _clarity(take.audio)
            - 3.5 * _bleed(take.audio)
            + 1.6 * _similarity(take, voice)
            - 2.2 * deviation
            - (0.0 if take.stopped else 3.5)
        )

    return max(takes, key=score)
