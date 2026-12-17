"""Verify delivery, caps and cleanup independently of the MLX checkpoint."""

import unittest
from collections.abc import Generator
from typing import override

import numpy as np

from voicelab_inference.caramel.mlx.contracts import Audio, Cancelled, Chunk
from voicelab_inference.caramel.mlx.runtime import CaramelMLX
from voicelab_models.caramel.model import SAMPLES_PER_FRAME, Request


def chunk(frames: int, *, eos: bool) -> Chunk:
    return Chunk(
        np.ones(frames * SAMPLES_PER_FRAME, dtype=np.float32), frames, eos, 0.01
    )


class Backend:
    def __init__(self) -> None:
        self.chunks = [chunk(2, eos=False), chunk(1, eos=True)]
        self.closed = False
        self.finished = 0

    def generate(self, request: Request, cancelled: Cancelled) -> Generator[Chunk]:
        try:
            yield from self.chunks
        finally:
            self.finished += 1

    def close(self) -> None:
        self.closed = True


class RuntimeTests(unittest.TestCase):
    @override
    def setUp(self) -> None:
        self.backend = Backend()
        self.runtime = CaramelMLX(factory=lambda: self.backend)
        self.addCleanup(self.runtime.close)
        self.request = Request(text="Say hello.", stream=True)
        self.audio: list[Audio] = []

    def test_even_chunk_and_odd_tail_share_one_timeline(self) -> None:
        metrics = self.runtime.synthesize(self.request, self.audio.append)
        self.assertEqual([a.samples for a in metrics.arrivals], [15360, 7680])
        self.assertEqual(metrics.frames, 3)
        self.assertEqual(metrics.audio_seconds, 0.48)
        self.assertEqual(metrics.output_rtf, metrics.generation_seconds / 0.48)
        self.assertEqual(metrics.codec_seconds, 0.02)
        self.assertEqual(metrics.first_pcm_seconds, metrics.arrivals[0].seconds)
        self.assertEqual(metrics.completion_state, "complete")
        self.runtime.close()
        self.assertTrue(self.backend.closed)

    def test_incomplete_take_keeps_partial_audio_and_excludes_rtf(self) -> None:
        self.backend.chunks = [chunk(1, eos=False)]
        for stream in (True, False):
            with self.subTest(stream=stream):
                metrics = self.runtime.synthesize(
                    Request(text="Hi", max_frames=1, stream=stream), self.audio.append
                )
                self.assertEqual(metrics.completion_state, "incomplete")
                self.assertEqual(metrics.audio_seconds, 0.16)
                self.assertIsNone(metrics.output_rtf)
        self.assertEqual(len(self.audio), 2)

    def test_cancel_closes_stream_and_releases_for_retry(self) -> None:
        with self.assertRaises(InterruptedError):
            self.runtime.synthesize_interruptible(
                self.request, self.audio.append, lambda: bool(self.audio)
            )
        self.assertEqual(len(self.audio), 1)
        self.assertEqual(self.backend.finished, 1)
        metrics = self.runtime.synthesize(self.request, self.audio.append)
        self.assertTrue(metrics.eos)
        self.assertEqual(self.backend.finished, 2)

    def test_reject_invalid_delivery_and_retry(self) -> None:
        for invalid in (
            np.zeros(0, dtype=np.float32),
            np.ones(17, dtype=np.float32),
            np.zeros((7680, 1), dtype=np.float32),
            np.full(7680, np.inf, dtype=np.float32),
        ):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                self.backend.chunks = [Chunk(invalid, 1, True, 0)]
                self.runtime.synthesize(self.request, self.audio.append)
        self.assertEqual(self.audio, [])
        self.backend.chunks = []
        with self.assertRaisesRegex(RuntimeError, "no audio"):
            self.runtime.synthesize(self.request, self.audio.append)
        self.backend.chunks = [chunk(1, eos=True), chunk(1, eos=True)]
        with self.assertRaisesRegex(ValueError, "past its stop"):
            self.runtime.synthesize(self.request, self.audio.append)
        self.assertEqual(len(self.audio), 1)
        self.backend.chunks = [chunk(2, eos=True)]
        self.assertTrue(self.runtime.synthesize(self.request, self.audio.append).eos)
