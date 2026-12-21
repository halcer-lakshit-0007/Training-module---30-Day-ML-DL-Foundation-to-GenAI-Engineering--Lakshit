"""Generate and partition an independent sequence-classification dataset."""

from dataclasses import dataclass

import numpy as np

from .config import (
    RANDOM_STATE,
    SEQUENCE_LENGTH,
    TEST_SAMPLES,
    TRAIN_SAMPLES,
    VALIDATION_SAMPLES,
)


@dataclass(frozen=True)
class SequenceSplit:
    train_x: np.ndarray
    train_y: np.ndarray
    validation_x: np.ndarray
    validation_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    train_ids: np.ndarray
    validation_ids: np.ndarray
    test_ids: np.ndarray


def make_parity_dataset() -> SequenceSplit:
    """Create sequences whose label is the parity of the entire sequence."""
    rng = np.random.default_rng(RANDOM_STATE)
    total = TRAIN_SAMPLES + VALIDATION_SAMPLES + TEST_SAMPLES
    x = rng.integers(0, 2, size=(total, SEQUENCE_LENGTH)).astype(np.float64)
    y = (x.sum(axis=1) % 2).astype(np.float64)

    permutation = rng.permutation(total)
    train_end = TRAIN_SAMPLES
    validation_end = train_end + VALIDATION_SAMPLES
    train_ids = permutation[:train_end]
    validation_ids = permutation[train_end:validation_end]
    test_ids = permutation[validation_end:]

    return SequenceSplit(
        train_x=x[train_ids],
        train_y=y[train_ids],
        validation_x=x[validation_ids],
        validation_y=y[validation_ids],
        test_x=x[test_ids],
        test_y=y[test_ids],
        train_ids=train_ids,
        validation_ids=validation_ids,
        test_ids=test_ids,
    )
