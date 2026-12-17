"""Check the English tokenizer, take selection and output conditioning offline."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from voicelab_inference.caramel.mlx.mastering import master
from voicelab_inference.caramel.mlx.prompt import TokenizerInput
from voicelab_inference.caramel.mlx.selection import Take, select
from voicelab_models.caramel.model import Request


class AudioTests(unittest.TestCase):
    def test_pause_tokens_voice_offset_and_capped_seed_shape(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            Tokenizer(
                WordLevel({"Hello": 0, "there": 1, "[UNK]": 2}, unk_token="[UNK]")
            ).save(str(path))
            encoder = TokenizerInput(path)
        text = "  Hello  <p:200> there <p:500><p:900> "
        prompt = encoder.encode(Request(text=text), 61, 8192)
        self.assertEqual(prompt.tokens, (1, 0, 73442, 1, 73443, 73444, 101))
        self.assertEqual(prompt.length, 68)
        self.assertEqual(
            prompt, encoder.encode(Request(text=text, max_frames=1), 61, 8192)
        )
        self.assertNotEqual(
            prompt.tokens,
            encoder.encode(Request(text=text, tone="thinking"), 61, 8192).tokens,
        )
        with self.assertRaisesRegex(ValueError, "context window"):
            encoder.encode(Request(text=text), 61, 69)

    def test_ranking_considers_voice_match_and_actual_stop(self) -> None:
        speech = np.sin(2 * np.pi * 200 * np.arange(15360) / 48000).astype(np.float32)
        reference = np.ones(64, dtype=np.float32)
        features = np.ones((1, 8, 64), dtype=np.float32)
        clean = Take(features, speech, True)
        other = Take(-features, speech, True)
        capped = Take(features, speech, False)
        self.assertIs(select([capped, other, clean], reference), clean)
        self.assertIs(select([capped], reference), capped)

    def test_mastering_preserves_length_and_limits_peaks_without_ffmpeg(self) -> None:
        silence = np.zeros(7680, dtype=np.float32)
        np.testing.assert_array_equal(master(silence, None), silence)
        speech = np.sin(np.arange(7680) * 0.1).astype(np.float32)
        audio = master(speech, None)
        self.assertEqual(audio.shape, speech.shape)
        self.assertTrue(np.isfinite(audio).all())
        self.assertGreater(float(np.max(np.abs(audio))), 0)
        self.assertLessEqual(float(np.max(np.abs(audio))), 0.857)
