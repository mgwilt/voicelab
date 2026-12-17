"""Generate Caramel 2 speech and retain timing and checkpoint evidence."""

import argparse
from typing import get_args

from pydantic import ValidationError

from voicelab.runs.synthesis.cli import RunArguments, add_run_arguments, run
from voicelab.runs.synthesis.execution import ModelEvidence
from voicelab_models.caramel.model import (
    MODEL_ID,
    MODEL_REVISION,
    SAMPLE_RATE,
    Request,
    Schedule,
    Tone,
    Voice,
)


class Arguments(RunArguments):
    voice: str | None
    tone: str | None
    schedule: str | None
    seed: int | None
    stream: bool
    steps: int | None
    best_of: int | None
    max_frames: int | None


def main() -> None:
    parser = argparse.ArgumentParser(description="Caramel 2 English speech on MLX")
    add_run_arguments(parser)
    parser.add_argument("--voice", choices=get_args(Voice))
    parser.add_argument("--tone", choices=get_args(Tone))
    parser.add_argument("--schedule", choices=get_args(Schedule))
    parser.add_argument("--seed", type=int, help="First take seed (default 697)")
    parser.add_argument(
        "--stream", action="store_true", help="Stream one take in 320 ms chunks"
    )
    parser.add_argument(
        "--steps", type=int, help="Flow steps (2 to 64, default 16 or 7 for streaming)"
    )
    parser.add_argument(
        "--best-of",
        type=int,
        choices=range(1, 5),
        help="Takes to rank (default 4 or 1 for streaming)",
    )
    parser.add_argument(
        "--max-frames", type=int, help="Limit generated 160 ms frames (1 to 4096)"
    )
    args = parser.parse_args(namespace=Arguments())
    controls = {
        "text": args.text,
        "stream": args.stream,
        "voice": args.voice,
        "tone": args.tone,
        "schedule": args.schedule,
        "seed": args.seed,
        "steps": args.steps,
        "best_of": args.best_of,
        "max_frames": args.max_frames,
    }
    try:
        request = Request.model_validate(
            {name: value for name, value in controls.items() if value is not None}
        )
    except ValidationError as exc:
        parser.error(str(exc))

    from voicelab_inference.caramel.mlx.runtime import CaramelMLX

    evidence = ModelEvidence(
        MODEL_ID,
        MODEL_REVISION,
        MODEL_ID,
        MODEL_REVISION,
        SAMPLE_RATE,
        ("mlx", "numpy", "scipy", "tokenizers", "pyloudnorm", "huggingface-hub"),
    )
    run(parser, args, request, CaramelMLX(), evidence)
