"""Reproducible disjoint source-task and low-label target-task partitions."""

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class TransferSplits:
    X_source_train: np.ndarray
    y_source_train: np.ndarray
    X_source_validation: np.ndarray
    y_source_validation: np.ndarray
    X_target_train: np.ndarray
    y_target_train: np.ndarray
    X_target_validation: np.ndarray
    y_target_validation: np.ndarray
    X_target_test: np.ndarray
    y_target_test: np.ndarray
    source_train_indices: np.ndarray
    source_validation_indices: np.ndarray
    target_train_indices: np.ndarray
    target_validation_indices: np.ndarray
    target_test_indices: np.ndarray
    manifest: Tuple[Dict[str, object], ...]


def prepare_transfer_data() -> TransferSplits:
    dataset = load_digits()
    features = np.asarray(dataset.data, dtype=np.float64) / 16.0
    digits = np.asarray(dataset.target, dtype=np.int64)
    indices = np.arange(digits.size)
    development_indices, test_indices = train_test_split(
        indices,
        test_size=0.25,
        random_state=42,
        stratify=digits,
    )
    source_pool_indices, target_pool_indices = train_test_split(
        development_indices,
        test_size=0.25,
        random_state=43,
        stratify=digits[development_indices],
    )
    source_labels = (digits % 2).astype(np.float64)
    source_train_indices, source_validation_indices = train_test_split(
        source_pool_indices,
        test_size=0.1,
        random_state=44,
        stratify=source_labels[source_pool_indices],
    )

    downstream_candidates = target_pool_indices[
        np.isin(digits[target_pool_indices], [0, 8])
    ]
    downstream_labels = (digits[downstream_candidates] == 8).astype(np.float64)
    target_train_indices, downstream_remaining = train_test_split(
        downstream_candidates,
        train_size=40,
        random_state=45,
        stratify=downstream_labels,
    )
    remaining_labels = (digits[downstream_remaining] == 8).astype(np.float64)
    target_validation_indices, _ = train_test_split(
        downstream_remaining,
        train_size=20,
        random_state=46,
        stratify=remaining_labels,
    )
    target_test_indices = test_indices[np.isin(digits[test_indices], [0, 8])]

    source_partitions = set(source_train_indices) | set(source_validation_indices)
    target_partitions = (
        set(target_train_indices)
        | set(target_validation_indices)
        | set(target_test_indices)
    )
    if source_partitions & target_partitions:
        raise RuntimeError("source pretraining and target evaluation rows overlap")
    if len(target_train_indices) != 40 or len(target_validation_indices) != 20:
        raise RuntimeError("target few-shot partitions do not have the declared sizes")

    partition_by_index = {int(index): "unused" for index in indices}
    for index in test_indices:
        partition_by_index[int(index)] = "held_out_other_digit"
    for selected, partition in (
        (source_train_indices, "source_train"),
        (source_validation_indices, "source_validation"),
        (target_train_indices, "target_train"),
        (target_validation_indices, "target_validation"),
        (target_test_indices, "target_test"),
    ):
        for index in selected:
            partition_by_index[int(index)] = partition
    manifest = tuple(
        {
            "dataset_row": int(index),
            "digit_label": int(digits[index]),
            "partition": partition_by_index[int(index)],
        }
        for index in indices
    )

    def X(selected: np.ndarray) -> np.ndarray:
        return features[selected]

    def parity(selected: np.ndarray) -> np.ndarray:
        return source_labels[selected]

    def eight_vs_zero(selected: np.ndarray) -> np.ndarray:
        return (digits[selected] == 8).astype(np.float64)

    return TransferSplits(
        X_source_train=X(source_train_indices),
        y_source_train=parity(source_train_indices),
        X_source_validation=X(source_validation_indices),
        y_source_validation=parity(source_validation_indices),
        X_target_train=X(target_train_indices),
        y_target_train=eight_vs_zero(target_train_indices),
        X_target_validation=X(target_validation_indices),
        y_target_validation=eight_vs_zero(target_validation_indices),
        X_target_test=X(target_test_indices),
        y_target_test=eight_vs_zero(target_test_indices),
        source_train_indices=source_train_indices,
        source_validation_indices=source_validation_indices,
        target_train_indices=target_train_indices,
        target_validation_indices=target_validation_indices,
        target_test_indices=target_test_indices,
        manifest=manifest,
    )
