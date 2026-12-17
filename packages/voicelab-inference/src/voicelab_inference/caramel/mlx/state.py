"""Keep MLX parameter initialization from advancing the caller's random key."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Protocol, runtime_checkable

import mlx.core as mx


@runtime_checkable
class KeyState(Protocol):
    def __getitem__(self, index: int) -> object: ...


def _key(state: KeyState) -> mx.array:
    key = state[0]
    if not isinstance(key, mx.array) or key.shape != (2,) or key.dtype != mx.uint32:
        raise TypeError("Unsupported MLX random state key")
    return key


@contextmanager
def preserve_random_key() -> Generator[None]:
    state = mx.random.state
    if not isinstance(state, KeyState):
        raise TypeError("Unsupported MLX random state container")
    saved = mx.array(_key(state))
    mx.eval(saved)
    try:
        yield
    finally:
        # The pinned MLX version stores mutable keys in a thread-local container.
        _key(state)[:] = saved
