"""Reference speech filtering, optional Opus round trip and loudness control."""
# Adapted from Cloudy's Caramel-2 for Voice Lab. See NOTICE and LICENSE.

import math
import subprocess

import numpy as np
import pyloudnorm as pyln
from numpy.typing import NDArray
from scipy import ndimage, signal

from voicelab_inference.caramel.mlx.contracts import Audio
from voicelab_models.caramel.model import SAMPLE_RATE


def _opus(y: NDArray[np.float64], ffmpeg: str) -> NDArray[np.float64]:
    rate = SAMPLE_RATE
    scale = min(1.0, 0.80 / max(float(np.max(np.abs(y))), 1e-9))
    fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
    ff = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
    enc = subprocess.check_output(
        [
            *ff,
            *fmt,
            "-i",
            "-",
            "-c:a",
            "libopus",
            "-application",
            "voip",
            "-b:a",
            "48k",
            "-frame_duration",
            "20",
            "-vbr",
            "on",
            "-f",
            "ogg",
            "-",
        ],
        input=(y * scale).astype("<f4").tobytes(),
        timeout=30,
    )
    dec = subprocess.check_output(
        [*ff, "-f", "ogg", "-c:a", "libopus", "-i", "-", *fmt, "-"],
        input=enc,
        timeout=30,
    )
    return np.frombuffer(dec, "<f4").astype(np.float64)[: len(y)] / scale


def _loudness(audio: NDArray[np.float64]) -> float:
    padded = np.pad(audio, (0, max(0, round(SAMPLE_RATE * 0.4) - len(audio))))
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(pyln.Meter(SAMPLE_RATE).integrated_loudness(padded))


def master(audio: Audio, ffmpeg: str | None) -> Audio:
    rate = SAMPLE_RATE
    target_lufs = -16.0
    x = np.asarray(audio, dtype=np.float64)
    if np.max(np.abs(x)) < 0.001:
        return x.astype(np.float32)

    # Clean voice high-pass at 72 Hz + subtle +1 dB presence at 2.7 kHz (Q = 0.8)
    sos = signal.butter(2, 72, btype="highpass", fs=rate, output="sos")
    y = signal.sosfilt(sos, x)
    w = 2.0 * math.pi * 2700.0 / rate
    a = 10.0 ** (1.0 / 40.0)
    alpha = math.sin(w) / 1.6
    mid = -2.0 * math.cos(w)
    y = signal.lfilter(
        [1.0 + alpha * a, mid, 1.0 - alpha * a],
        [1.0 + alpha / a, mid, 1.0 - alpha / a],
        y,
    )
    if ffmpeg is not None:
        y = _opus(y, ffmpeg)

    before = _loudness(y)
    gain = (
        min(24.0, target_lufs - before)
        if (np.isfinite(before) and before > -55.0)
        else 0.0
    )
    size = rate // 1000
    peaks = np.maximum.reduceat(np.abs(y), np.arange(0, len(y), size))
    ceiling = 10.0 ** (-1.35 / 20.0)
    for _ in range(3):
        factor = 10.0 ** (gain / 20.0)
        trim = np.minimum(
            0.0, 20.0 * np.log10(ceiling / np.maximum(peaks * factor, 1e-9))
        )
        if trim.min() < 0.0:
            held = ndimage.minimum_filter1d(trim, 45, origin=10, mode="nearest")
            smooth = ndimage.gaussian_filter1d(held, 4, truncate=2.5, mode="nearest")
            env = np.interp(np.arange(len(y)) / size, np.arange(len(smooth)), smooth)
            out = y * (10.0 ** ((gain + env) / 20.0))
        else:
            out = y * factor
        after = _loudness(out)
        if (
            not np.isfinite(after)
            or not np.isfinite(before)
            or before <= -55.0
            or gain >= 24.0
            or (target_lufs - after) < 0.06
        ):
            break
        gain = min(24.0, gain + target_lufs - after)
    peak = float(np.max(np.abs(out)))
    if peak > ceiling:
        out = out * (ceiling / peak)
    return out.astype(np.float32)
