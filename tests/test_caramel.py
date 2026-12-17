"""Caramel CLI, site and conversation contracts without weights or MLX."""

import io
import sys
import unittest
from collections.abc import Callable
from contextlib import redirect_stderr
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from pydantic import ValidationError

from voicelab.conversations.contracts import Audio
from voicelab.models.caramel.cli import main
from voicelab_core.synthesis import ChunkArrival, SynthesisMetrics
from voicelab_models.caramel.model import MODEL_ID, MODEL_REVISION, SAMPLE_RATE, Request
from voicelab_web.app import create_app
from voicelab_web.conversations.adapters.synthesis import SynthesisVoice
from voicelab_web.conversations.requests import REQUEST, CaramelConversation
from voicelab_web.models.synthesis.service import Delivery, SynthesisService
from voicelab_web.schemas import ServerConfig
from voicelab_web.transport.pcm import Audio as Samples


class Capture:
    def __init__(self) -> None:
        self.requests: list[Request] = []
        self.interrupt: Callable[[], None] | None = None
        self.closed = False

    def synthesize(
        self, request: Request, emit: Callable[[Samples], None]
    ) -> SynthesisMetrics:
        raise AssertionError(
            "The site must propagate cancellation before the first chunk"
        )

    def synthesize_interruptible(
        self,
        request: Request,
        emit: Callable[[Samples], None],
        cancelled: Callable[[], bool],
    ) -> SynthesisMetrics:
        self.requests.append(request)
        if self.interrupt is not None:
            self.interrupt()
        if cancelled():
            raise InterruptedError("Interrupted before output")
        emit(np.full(7680, 0.25, dtype=np.float32))
        return SynthesisMetrics(
            0.08, 0.16, 0.5, 0.07, 0.01, 1, True, (ChunkArrival(0.07, 7680),)
        )

    def close(self) -> None:
        self.closed = True


class RequestTests(unittest.TestCase):
    def test_invalid_controls_are_rejected(self) -> None:
        for fields in (
            {"text": " "},
            {"text": "a" * 2001},
            {"voice": "other"},
            {"tone": "quiet"},
            {"seed": True},
            {"seed": -1},
            {"seed": 2**32},
            {"schedule": "other"},
            {"steps": 1},
            {"steps": 65},
            {"steps": 7.0},
            {"best_of": 0},
            {"best_of": 5},
            {"stream": "true"},
            {"stream": True, "best_of": 2},
            {"max_frames": 0},
            {"max_frames": 4097},
            {"ref_audio": "unavailable"},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValidationError):
                Request.model_validate({"text": "Hello", **fields})

    def test_cli_defaults_and_explicit_overrides(self) -> None:
        for options, expected in (
            ([], Request(text="Hello", steps=16, best_of=4, seed=697)),
            (["--stream"], Request(text="Hello", stream=True, steps=7, best_of=1)),
            (
                [
                    "--voice",
                    "caramel-2-male",
                    "--tone",
                    "shout",
                    "--seed",
                    "12",
                    "--steps",
                    "10",
                    "--best-of",
                    "3",
                    "--schedule",
                    "linear120_185",
                    "--max-frames",
                    "40",
                ],
                Request(
                    text="Hello",
                    voice="caramel-2-male",
                    tone="shout",
                    seed=12,
                    steps=10,
                    best_of=3,
                    schedule="linear120_185",
                    max_frames=40,
                ),
            ),
        ):
            with (
                self.subTest(options=options),
                patch.object(
                    sys,
                    "argv",
                    ["caramel", "--text", "Hello", "--output", "unused", *options],
                ),
                patch("voicelab.models.caramel.cli.run") as run,
            ):
                main()
                run.assert_called_once()
                self.assertEqual(run.call_args.args[2], expected)
                evidence = run.call_args.args[4]
                self.assertEqual(evidence.model, MODEL_ID)
                self.assertEqual(evidence.checkpoint_revision, MODEL_REVISION)
                self.assertEqual(evidence.sample_rate, 48000)

    def test_invalid_cli_combination_stops_before_loading(self) -> None:
        with (
            patch.object(
                sys,
                "argv",
                [
                    "caramel",
                    "--text",
                    "Hello",
                    "--output",
                    "unused",
                    "--best-of",
                    "3",
                    "--stream",
                ],
            ),
            patch("voicelab.models.caramel.cli.run") as run,
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            main()
        self.assertEqual(error.exception.code, 2)
        run.assert_not_called()


class WebTests(unittest.TestCase):
    def test_web_socket_validates_before_load_and_delivers_48khz(self) -> None:
        backend = Capture()
        headers = {"origin": "http://testserver"}
        with (
            patch(
                "voicelab_inference.caramel.mlx.runtime.CaramelMLX",
                return_value=backend,
            ) as factory,
            TestClient(create_app(ServerConfig())) as client,
        ):
            with client.websocket_connect(
                "/api/caramel/session", headers=headers
            ) as socket:
                socket.send_json({"text": "Hello", "stream": True, "best_of": 3})
                self.assertEqual(socket.receive_json()["type"], "error")
            factory.assert_not_called()
            request = Request(
                text="Wait. <p:500> Ready?",
                tone="happy",
                voice="caramel-2-male",
                stream=True,
            )
            with client.websocket_connect(
                "/api/caramel/session", headers=headers
            ) as socket:
                socket.send_text(request.model_dump_json())
                self.assertEqual(
                    socket.receive_json(), {"type": "ready", "sample_rate": 48000}
                )
                self.assertEqual(len(socket.receive_bytes()), 15360)
                result = socket.receive_json()
                self.assertEqual(result["type"], "complete")
                self.assertEqual(result["metrics"]["output_rtf"], 0.5)
            self.assertEqual(backend.requests, [request])
        self.assertTrue(backend.closed)

    def test_cascade_defaults_to_streaming_and_replaces_only_text(self) -> None:
        conversation = REQUEST.validate_python(
            {
                "model": "caramel",
                "settings": {"text": "Example", "tone": "serious", "seed": 7},
            }
        )
        assert isinstance(conversation, CaramelConversation)
        backend = Capture()
        service = SynthesisService(Request, lambda: backend, SAMPLE_RATE)
        voice = SynthesisVoice(service, conversation.settings)
        received: list[Audio] = []

        def receive(value: object) -> None:
            if isinstance(value, Audio):
                received.append(value)

        voice.speak("New words", receive, lambda: False)
        self.assertEqual(
            backend.requests,
            [
                Request(
                    text="New words",
                    tone="serious",
                    seed=7,
                    steps=7,
                    best_of=1,
                    stream=True,
                )
            ],
        )
        self.assertEqual(received[0].sample_rate, 48000)
        voice.close()
        self.assertTrue(backend.closed)

    def test_disconnect_cancels_buffered_work_and_allows_reuse(self) -> None:
        backend = Capture()
        service = SynthesisService(Request, lambda: backend, SAMPLE_RATE)
        delivery = Delivery()
        backend.interrupt = delivery.cancelled.set
        service.generate(Request(text="First"), delivery)
        self.assertTrue(delivery.events.empty())
        backend.interrupt = None
        fresh = Delivery()
        service.generate(Request(text="Second"), fresh)
        self.assertIsInstance(fresh.poll(), bytes)
        self.assertIsInstance(fresh.poll(), SynthesisMetrics)
        service.unload()
