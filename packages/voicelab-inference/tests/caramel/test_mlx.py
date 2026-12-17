"""Small MLX fixtures for seeded initialization and cached projection loading."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import mlx.core as mx
except ImportError as exc:
    raise unittest.SkipTest("Caramel MLX tests need MLX") from exc

from voicelab_inference.caramel.mlx.state import preserve_random_key
from voicelab_inference.caramel.mlx.weights import acoustic_weights


class MLXTests(unittest.TestCase):
    def test_failed_initialization_restores_random_sequence(self) -> None:
        with preserve_random_key():
            mx.random.seed(27)
            expected = np.asarray(mx.random.normal((10,)))
            mx.random.seed(27)
            with self.assertRaises(ValueError), preserve_random_key():
                mx.eval(mx.random.normal((12,)))
                raise ValueError("Failed to load")
            actual = np.asarray(mx.random.normal((10,)))
            np.testing.assert_array_equal(actual, expected)

    def test_fused_weights_preserve_projection_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.safetensors"
            mx.save_safetensors(
                path,
                {
                    f"feat_decoder.estimator.self_attn.{name}_proj.weight": mx.full(
                        (1, 2), value
                    )
                    for name, value in (("v", 3), ("q", 1), ("k", 2))
                },
            )
            weights = dict(acoustic_weights(path))
        self.assertEqual(list(weights), ["estimator.self_attn.qkv_proj.weight"])
        combined = weights["estimator.self_attn.qkv_proj.weight"]
        self.assertEqual(combined.dtype, mx.bfloat16)
        np.testing.assert_array_equal(
            np.asarray(combined.astype(mx.float32)), [[1, 1], [2, 2], [3, 3]]
        )
