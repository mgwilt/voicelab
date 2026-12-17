"""Own the loaded Caramel networks. Each synthesis has its own decoding state."""
# Adapted from Cloudy's Caramel-2 for Voice Lab. See NOTICE and LICENSE.

import shutil
from collections.abc import Generator, Iterator
from contextlib import closing
from time import perf_counter

import mlx.core as mx
import numpy as np

from voicelab_inference.caramel.mlx.acoustic import AcousticModel
from voicelab_inference.caramel.mlx.config import Config
from voicelab_inference.caramel.mlx.contracts import (
    Audio,
    Cancelled,
    Chunk,
    check_cancelled,
)
from voicelab_inference.caramel.mlx.generation import Frame, PatchGenerator
from voicelab_inference.caramel.mlx.mastering import master
from voicelab_inference.caramel.mlx.prompt import TokenizerInput
from voicelab_inference.caramel.mlx.selection import Take, select
from voicelab_inference.caramel.mlx.state import preserve_random_key
from voicelab_inference.caramel.mlx.vocoder import Vocoder
from voicelab_inference.caramel.mlx.weights import (
    VoicePrefix,
    acoustic_weights,
    checkpoint,
    load_voices,
)
from voicelab_models.caramel.model import Request


class Engine:
    def __init__(self) -> None:
        if mx.default_device() != mx.gpu:
            raise RuntimeError("Caramel 2 requires the MLX GPU device")
        root = checkpoint()
        self.config = Config.model_validate_json((root / "config.json").read_bytes())
        self.tokenizer = TokenizerInput(root / "tokenizer.json")
        self.voices = load_voices(root / "voices.safetensors")
        with preserve_random_key():
            model = AcousticModel(self.config)
        model.load_weights(acoustic_weights(root / "model.safetensors"), strict=True)
        model.eval()
        mx.eval(model.parameters())
        self.generator: PatchGenerator | None = PatchGenerator(model, self.config)
        self.vocoder = Vocoder(root / "vocoder.safetensors", self.config.vocoder_rates)
        self.ffmpeg = shutil.which("ffmpeg")

    def close(self) -> None:
        self.generator = None
        self.vocoder.close()
        self.voices.clear()
        mx.synchronize()
        mx.clear_cache()

    def generate(self, request: Request, cancelled: Cancelled) -> Generator[Chunk]:
        if self.generator is None:
            raise RuntimeError("Caramel is closed")
        voice = self.voices[request.voice]
        prompt = self.tokenizer.encode(request, voice.length, self.config.max_length)
        try:
            with closing(
                self.generator.frames(request, prompt, voice, cancelled)
            ) as frames:
                if request.stream:
                    yield from self._stream(frames, cancelled)
                else:
                    yield self._ranked(frames, voice, request.best_of, cancelled)
        finally:
            mx.synchronize()
            mx.clear_cache()

    def _stream(
        self, frames: Iterator[Frame], cancelled: Cancelled
    ) -> Generator[Chunk]:
        history: dict[str, mx.array] = {}
        pending: list[mx.array] = []
        stopped = False
        for frame in frames:
            stopped = frame.stops[0]
            pending.append(frame.patches)
            if len(pending) == 2:
                check_cancelled(cancelled)
                start = perf_counter()
                audio = self.vocoder.decode(mx.concatenate(pending, axis=1), history)
                yield Chunk(audio, 2, stopped, perf_counter() - start)
                pending.clear()
        if pending:
            check_cancelled(cancelled)
            start = perf_counter()
            audio = self.vocoder.decode(pending[0], history)
            yield Chunk(audio, 1, stopped, perf_counter() - start)

    def _decode(self, patches: mx.array, cancelled: Cancelled) -> Audio:
        # Bound peak memory and cancellation latency on long buffered takes.
        block = 64 * self.config.patch_size
        if patches.shape[1] <= block:
            return self.vocoder.decode(patches)
        history: dict[str, mx.array] = {}
        chunks: list[Audio] = []
        for offset in range(0, patches.shape[1], block):
            check_cancelled(cancelled)
            chunks.append(
                self.vocoder.decode(patches[:, offset : offset + block, :], history)
            )
        return np.concatenate(chunks)

    def _ranked(
        self,
        frames: Iterator[Frame],
        voice: VoicePrefix,
        batch: int,
        cancelled: Cancelled,
    ) -> Chunk:
        sequences: list[list[mx.array]] = [[] for _ in range(batch)]
        stops = (False,) * batch
        for frame in frames:
            for index, stopped in enumerate(stops):
                if not stopped:
                    sequences[index].append(frame.patches[index : index + 1])
            stops = frame.stops

        takes: list[Take] = []
        start = perf_counter()
        for sequence, stopped in zip(sequences, stops, strict=True):
            check_cancelled(cancelled)
            patches = mx.concatenate(sequence, axis=1)
            audio = self._decode(patches, cancelled)
            # Discard free vocoder workspaces between takes. Leave the process
            # memory policy unchanged for other resident MLX models.
            mx.clear_cache()
            takes.append(
                Take(
                    np.array(patches.astype(mx.float32), dtype=np.float32),
                    audio,
                    stopped,
                )
            )
        codec_seconds = perf_counter() - start
        check_cancelled(cancelled)
        best = select(takes, voice.vector)
        check_cancelled(cancelled)
        audio = master(best.audio, self.ffmpeg)
        return Chunk(
            audio,
            best.patches.shape[1] // self.config.patch_size,
            best.stopped,
            codec_seconds,
        )
