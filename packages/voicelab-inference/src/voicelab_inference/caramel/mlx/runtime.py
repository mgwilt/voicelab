"""Resident Caramel 2 ownership and output-timeline measurements."""

import platform
import threading
from collections.abc import Callable
from contextlib import closing
from time import perf_counter

import numpy as np

from voicelab_core.synthesis import ChunkArrival, SynthesisMetrics
from voicelab_inference.caramel.mlx.contracts import (
    Audio,
    Backend,
    Cancelled,
    check_cancelled,
)
from voicelab_models.caramel.model import SAMPLE_RATE, SAMPLES_PER_FRAME, Request


def _load() -> Backend:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Caramel 2 requires Apple Silicon macOS and MLX")
    from voicelab_inference.caramel.mlx.engine import Engine

    return Engine()


class CaramelMLX:
    implementation = "caramel-2-mlx"
    precision = "bfloat16 (acoustic), float32 (vocoder)"
    device = "mlx"

    def __init__(self, *, factory: Callable[[], Backend] = _load) -> None:
        self._factory = factory
        self._backend: Backend | None = None
        self._lock = threading.Lock()

    def _resident(self) -> Backend:
        if self._backend is None:
            self._backend = self._factory()
        return self._backend

    def load(self) -> None:
        with self._lock:
            self._resident()

    def close(self) -> None:
        with self._lock:
            backend, self._backend = self._backend, None
            if backend is not None:
                backend.close()

    def synthesize(
        self, request: Request, emit: Callable[[Audio], None]
    ) -> SynthesisMetrics:
        return self.synthesize_interruptible(request, emit, lambda: False)

    def synthesize_interruptible(
        self, request: Request, emit: Callable[[Audio], None], cancelled: Cancelled
    ) -> SynthesisMetrics:
        with self._lock:
            check_cancelled(cancelled)
            backend = self._resident()
            check_cancelled(cancelled)
            start = perf_counter()
            arrivals: list[ChunkArrival] = []
            frames = 0
            codec = 0.0
            eos = False
            with closing(backend.generate(request, cancelled)) as chunks:
                for chunk in chunks:
                    check_cancelled(cancelled)
                    audio = chunk.audio
                    if (
                        audio.ndim != 1
                        or chunk.frames < 1
                        or audio.size != SAMPLES_PER_FRAME * chunk.frames
                        or not np.isfinite(audio).all()
                    ):
                        raise ValueError(
                            "Caramel must return finite mono audio at 48 kHz"
                        )
                    frames += chunk.frames
                    if eos or frames > request.max_frames:
                        raise ValueError(
                            "Caramel continued past its stop or frame limit"
                        )
                    arrivals.append(
                        ChunkArrival(perf_counter() - start, int(audio.size))
                    )
                    codec += chunk.codec_seconds
                    eos = chunk.eos
                    emit(audio)
            if not arrivals:
                raise RuntimeError("Caramel generated no audio")
            elapsed = perf_counter() - start
            duration = frames * SAMPLES_PER_FRAME / SAMPLE_RATE
            return SynthesisMetrics(
                generation_seconds=elapsed,
                audio_seconds=duration,
                output_rtf=elapsed / duration if eos else None,
                first_pcm_seconds=arrivals[0].seconds,
                codec_seconds=codec,
                frames=frames,
                eos=eos,
                arrivals=tuple(arrivals),
            )
