"""Map English text and pause hints to Caramel 2 token IDs and cache limits."""
# Adapted from Cloudy's Caramel-2 for Voice Lab. See NOTICE and LICENSE.

import re
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

from voicelab_models.caramel.model import Request, Tone

STYLES: dict[Tone, str] = {
    "normal": "",
    "thinking": "thoughtful and warm, speaking clearly with little pauses",
    "happy": "warm, smiling, cheerful tone",
    "excited": "joyful, warm and animated, speaking clearly at an easy pace",
    "serious": "serious, lower pitched, slow and restrained",
    "shout": "shouting loudly, projecting the voice over a long distance",
}
BOS_ID = 1
AUDIO_START_ID = 101
PAUSE_TOKENS = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
PAUSE_RE = re.compile("(" + "|".join(map(re.escape, PAUSE_TOKENS)) + ")")


@dataclass(frozen=True)
class Prompt:
    tokens: tuple[int, ...]
    length: int
    cache_length: int
    noise_length: int


class TokenizerInput:
    def __init__(self, path: Path) -> None:
        self._tokenizer = Tokenizer.from_file(str(path))

    def encode(self, request: Request, voice_length: int, context: int) -> Prompt:
        style = STYLES[request.tone]
        text = f"({style}){request.text}" if style else request.text
        tokens = [BOS_ID]
        for chunk in PAUSE_RE.split(re.sub(r"\s+", " ", text.strip())):
            if chunk in PAUSE_TOKENS:
                tokens.append(PAUSE_TOKENS[chunk])
            elif chunk.strip():
                tokens.extend(
                    self._tokenizer.encode(chunk.strip(), add_special_tokens=False).ids
                )
        tokens.append(AUDIO_START_ID)
        length = voice_length + len(tokens)
        # MLX's seeded samples depend on tensor shape. Keep the reference noise
        # length even when the caller requests only the first few frames.
        limit = min(4096, 6 * (len(tokens) - 1) + 10, context - length - 1)
        if limit < 1:
            raise ValueError("Caramel text and voice exceed the context window")
        cache_length = 512
        while cache_length < length + limit + 4:
            cache_length *= 2
        return Prompt(tuple(tokens), length, min(cache_length, context), limit)
