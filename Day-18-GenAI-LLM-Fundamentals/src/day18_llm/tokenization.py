"""Tokenization inspection for varied inputs."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TokenizationSample:
    text: str
    num_characters: int
    token_ids: list[int]
    tokens: list[str]
    num_tokens: int

    @property
    def ratio(self) -> float:
        """Characters per token ratio."""
        if self.num_tokens == 0:
            return 0.0
        return round(self.num_characters / self.num_tokens, 2)


def inspect_tokenization(
    tokenizer: object,
    texts: list[str],
) -> list[TokenizationSample]:
    """Tokenize each text and record token IDs, tokens, and counts.

    Args:
        tokenizer: A HF tokenizer with encode and convert_ids_to_tokens.
        texts: Input strings to inspect.

    Returns:
        A list of TokenizationSample entries.
    """
    samples: list[TokenizationSample] = []
    for text in texts:
        token_ids = tokenizer.encode(text)
        tokens = tokenizer.convert_ids_to_tokens(token_ids)
        samples.append(TokenizationSample(
            text=text,
            num_characters=len(text),
            token_ids=token_ids,
            tokens=tokens,
            num_tokens=len(token_ids),
        ))
    return samples


TOKENIZATION_SAMPLES = [
    "Support tickets",
    "Support tickets describe a problem clearly.",
    "Hello, world!",
    "A very long word: antidisestablishmentarianism",
    "Numbers 42 and 3.14159",
    "",
]