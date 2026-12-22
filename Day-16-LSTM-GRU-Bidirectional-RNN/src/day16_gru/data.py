"""Character vocabulary and chronological next-token windows."""

from dataclasses import dataclass

import numpy as np

CORPUS = (
    "Support tickets describe a problem clearly. "
    "A good ticket includes the affected service, the observed behavior, "
    "the time of impact, and any useful evidence. "
    "The engineering team triages tickets, assigns an owner, "
    "and records the resolution. "
)


@dataclass(frozen=True)
class CharacterVocabulary:
    token_to_id: dict[str, int]
    id_to_token: dict[int, str]

    @property
    def size(self) -> int:
        return len(self.token_to_id)

    def encode(self, text: str) -> np.ndarray:
        unknown = self.token_to_id["<UNK>"]
        return np.array([self.token_to_id.get(token, unknown) for token in text], dtype=np.int64)

    def decode(self, ids: np.ndarray) -> str:
        return "".join(self.id_to_token[int(token)] for token in ids)


@dataclass(frozen=True)
class SequenceSplit:
    train_x: np.ndarray
    train_y: np.ndarray
    validation_x: np.ndarray
    validation_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    vocab: CharacterVocabulary
    corpus_length: int


def build_vocabulary(text: str) -> CharacterVocabulary:
    symbols = ["<UNK>", *sorted(set(text))]
    token_to_id = {token: index for index, token in enumerate(symbols)}
    id_to_token = {index: token for token, index in token_to_id.items()}
    return CharacterVocabulary(token_to_id, id_to_token)


def make_windows(
    ids: np.ndarray,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(ids) <= window_size:
        raise ValueError("The text split is shorter than the window size.")
    x = np.stack([ids[index:index + window_size] for index in range(len(ids) - window_size)])
    y = np.stack([ids[index + 1:index + window_size + 1] for index in range(len(ids) - window_size)])
    return x, y


def make_text_split(corpus: str = CORPUS, window_size: int = 12) -> SequenceSplit:
    vocab = build_vocabulary(corpus)
    ids = vocab.encode(corpus)

    train_end = int(len(ids) * 0.70)
    validation_end = int(len(ids) * 0.85)
    train_ids = ids[:train_end]
    validation_ids = ids[train_end:validation_end]
    test_ids = ids[validation_end:]

    train_x, train_y = make_windows(train_ids, window_size)
    validation_x, validation_y = make_windows(validation_ids, window_size)
    test_x, test_y = make_windows(test_ids, window_size)
    return SequenceSplit(
        train_x=train_x,
        train_y=train_y,
        validation_x=validation_x,
        validation_y=validation_y,
        test_x=test_x,
        test_y=test_y,
        vocab=vocab,
        corpus_length=len(ids),
    )
