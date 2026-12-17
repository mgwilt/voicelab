"""Caramel 2 checkpoint and controls shared by direct runs and calls."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

MODEL_ID = "naklecha/caramel-2"
MODEL_REVISION = "c9d3330b16626cbbf49339387c67386326aed792"
SAMPLE_RATE = 48_000
SAMPLES_PER_FRAME = 7_680

Voice = Literal["caramel-2-female", "caramel-2-male"]
Tone = Literal["normal", "thinking", "happy", "excited", "serious", "shout"]
Schedule = Literal["cosine125_180", "cosine130_185", "linear120_185", "flat125"]


def _steps(values: dict[str, object]) -> int:
    return 7 if values.get("stream") else 16


def _takes(values: dict[str, object]) -> int:
    return 1 if values.get("stream") else 4


class Request(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    text: str = Field(min_length=1, max_length=2000)
    voice: Voice = "caramel-2-female"
    tone: Tone = "normal"
    schedule: Schedule = "cosine125_180"
    seed: int = Field(default=697, ge=0, le=2**32 - 1)
    stream: bool = False
    steps: int = Field(default_factory=_steps, ge=2, le=64)
    best_of: int = Field(default_factory=_takes, ge=1, le=4)
    max_frames: int = Field(default=4096, ge=1, le=4096)

    @model_validator(mode="after")
    def validate_content(self) -> Self:
        if not self.text.strip():
            raise ValueError("Enter text to speak")
        if self.stream and self.best_of != 1:
            raise ValueError("Streaming supports one take. Use best_of=1.")
        return self
