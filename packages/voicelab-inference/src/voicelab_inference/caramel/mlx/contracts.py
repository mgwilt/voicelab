"""Typed boundary between resident inference and measured audio delivery."""

from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from voicelab_models.caramel.model import Request

type Audio = NDArray[np.float32]
type Cancelled = Callable[[], bool]


def check_cancelled(cancelled: Cancelled) -> None:
    if cancelled():
        raise InterruptedError("Caramel synthesis interrupted")


@dataclass(frozen=True)
class Chunk:
    audio: Audio
    frames: int
    eos: bool
    codec_seconds: float


class Backend(Protocol):
    def generate(self, request: Request, cancelled: Cancelled) -> Generator[Chunk]: ...
    def close(self) -> None: ...
