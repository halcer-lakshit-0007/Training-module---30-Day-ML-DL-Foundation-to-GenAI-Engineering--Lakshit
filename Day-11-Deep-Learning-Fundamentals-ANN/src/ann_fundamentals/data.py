"""Bundled dataset loading, stratified splitting, and train-only scaling."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ann_fundamentals.config import TrainingConfig


@dataclass(frozen=True)
class DatasetSplits:
    X_train: np.ndarray
    y_train: np.ndarray
    X_validation: np.ndarray
    y_validation: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray
    feature_names: Tuple[str, ...]
    scaler: StandardScaler


def load_dataset() -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
    """Return breast-cancer features with malignant encoded as positive (1)."""
    dataset = load_breast_cancer()
    features = np.asarray(dataset.data, dtype=np.float64)
    labels = (np.asarray(dataset.target) == 0).astype(np.float64)
    names = tuple(str(name) for name in dataset.feature_names)
    return features, labels, names


def prepare_data(
    features: np.ndarray,
    labels: np.ndarray,
    feature_names: Tuple[str, ...],
    config: TrainingConfig,
) -> DatasetSplits:
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("features must be a non-empty 2D array")
    if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
        raise ValueError("labels must be a 1D array aligned with features")
    if len(feature_names) != features.shape[1]:
        raise ValueError("feature_names must match the feature columns")
    if not np.isfinite(features).all() or not np.isfinite(labels).all():
        raise ValueError("features and labels must contain only finite values")
    if not np.array_equal(np.unique(labels), np.array([0.0, 1.0])):
        raise ValueError("labels must contain both binary classes encoded as 0 and 1")
    if np.bincount(labels.astype(np.int64)).min() < 5:
        raise ValueError("each class needs at least five rows for stratified splits")

    indices = np.arange(features.shape[0])
    train_validation_indices, test_indices = train_test_split(
        indices,
        test_size=config.test_fraction,
        random_state=config.seed,
        stratify=labels,
    )
    relative_validation_fraction = config.validation_fraction / (
        1.0 - config.test_fraction
    )
    train_indices, validation_indices = train_test_split(
        train_validation_indices,
        test_size=relative_validation_fraction,
        random_state=config.seed,
        stratify=labels[train_validation_indices],
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(features[train_indices])
    X_validation = scaler.transform(features[validation_indices])
    X_test = scaler.transform(features[test_indices])

    return DatasetSplits(
        X_train=X_train,
        y_train=labels[train_indices],
        X_validation=X_validation,
        y_validation=labels[validation_indices],
        X_test=X_test,
        y_test=labels[test_indices],
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices,
        feature_names=feature_names,
        scaler=scaler,
    )
