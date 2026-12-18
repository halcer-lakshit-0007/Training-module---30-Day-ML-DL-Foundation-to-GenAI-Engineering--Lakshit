"""A small binary MLP implemented with NumPy forward and backward passes."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ann_fundamentals.config import TrainingConfig


@dataclass(frozen=True)
class TrainingHistory:
    epochs: Tuple[Dict[str, float], ...]
    best_epoch: int
    stopped_early: bool


class BinaryMLP:
    """One-hidden-layer ReLU network with a sigmoid binary output."""

    def __init__(self, input_dim: int, hidden_units: int, seed: int):
        if input_dim < 1:
            raise ValueError("input_dim must be positive")
        if hidden_units < 1:
            raise ValueError("hidden_units must be positive")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        self.input_dim = input_dim
        self.hidden_units = hidden_units
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(
            0.0, np.sqrt(2.0 / input_dim), size=(input_dim, hidden_units)
        )
        self.b1 = np.zeros(hidden_units, dtype=np.float64)
        self.W2 = rng.normal(
            0.0, np.sqrt(1.0 / hidden_units), size=(hidden_units, 1)
        )
        self.b2 = np.zeros(1, dtype=np.float64)

    @staticmethod
    def _validate_features(features: np.ndarray, input_dim: int) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2 or features.shape[0] == 0:
            raise ValueError("features must be a non-empty 2D array")
        if features.shape[1] != input_dim:
            raise ValueError(
                f"expected {input_dim} features per row, got {features.shape[1]}"
            )
        if not np.isfinite(features).all():
            raise ValueError("features must contain only finite values")
        return features

    @staticmethod
    def _validate_labels(labels: np.ndarray, rows: int) -> np.ndarray:
        labels = np.asarray(labels, dtype=np.float64)
        if labels.ndim != 1 or labels.shape[0] != rows:
            raise ValueError("labels must be a 1D array aligned with features")
        if not np.isfinite(labels).all() or not np.isin(labels, [0.0, 1.0]).all():
            raise ValueError("labels must contain only finite binary values 0 and 1")
        return labels

    def _forward(
        self, features: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        hidden_linear = features @ self.W1 + self.b1
        hidden_activation = np.maximum(0.0, hidden_linear)
        logits = (hidden_activation @ self.W2 + self.b2).reshape(-1)
        return hidden_linear, hidden_activation, logits

    @staticmethod
    def _sigmoid(logits: np.ndarray) -> np.ndarray:
        probabilities = np.empty_like(logits, dtype=np.float64)
        positive = logits >= 0
        probabilities[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
        exp_logits = np.exp(logits[~positive])
        probabilities[~positive] = exp_logits / (1.0 + exp_logits)
        return probabilities

    @staticmethod
    def binary_cross_entropy(labels: np.ndarray, logits: np.ndarray) -> float:
        labels = np.asarray(labels, dtype=np.float64)
        logits = np.asarray(logits, dtype=np.float64)
        if labels.shape != logits.shape or labels.ndim != 1:
            raise ValueError("labels and logits must be aligned 1D arrays")
        if labels.size == 0:
            raise ValueError("loss requires at least one sample")
        return float(np.mean(np.logaddexp(0.0, logits) - labels * logits))

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        features = self._validate_features(features, self.input_dim)
        _, _, logits = self._forward(features)
        return self._sigmoid(logits)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_validation: np.ndarray,
        y_validation: np.ndarray,
        config: TrainingConfig,
    ) -> TrainingHistory:
        X_train = self._validate_features(X_train, self.input_dim)
        y_train = self._validate_labels(y_train, X_train.shape[0])
        X_validation = self._validate_features(X_validation, self.input_dim)
        y_validation = self._validate_labels(
            y_validation, X_validation.shape[0]
        )
        rng = np.random.default_rng(config.seed)
        best_validation_loss = float("inf")
        best_parameters: Optional[Tuple[np.ndarray, ...]] = None
        best_epoch = 0
        epochs_without_improvement = 0
        epoch_rows: List[Dict[str, float]] = []
        stopped_early = False
        parameters = (self.W1, self.b1, self.W2, self.b2)
        velocities = tuple(np.zeros_like(value) for value in parameters)
        first_moments = tuple(np.zeros_like(value) for value in parameters)
        second_moments = tuple(np.zeros_like(value) for value in parameters)
        optimizer_step = 0

        for epoch in range(1, config.max_epochs + 1):
            permutation = rng.permutation(X_train.shape[0])
            for start in range(0, X_train.shape[0], config.batch_size):
                batch_indices = permutation[start:start + config.batch_size]
                batch_features = X_train[batch_indices]
                batch_labels = y_train[batch_indices]

                hidden_linear, hidden_activation, logits = self._forward(
                    batch_features
                )
                probabilities = self._sigmoid(logits)
                output_gradient = (
                    probabilities - batch_labels
                ).reshape(-1, 1) / batch_features.shape[0]
                W2_gradient = hidden_activation.T @ output_gradient
                b2_gradient = output_gradient.sum(axis=0)
                hidden_gradient = output_gradient @ self.W2.T
                hidden_gradient[hidden_linear <= 0.0] = 0.0
                W1_gradient = batch_features.T @ hidden_gradient
                b1_gradient = hidden_gradient.sum(axis=0)
                if not config.train_hidden_layer:
                    W1_gradient.fill(0.0)
                    b1_gradient.fill(0.0)
                gradients = (
                    W1_gradient,
                    b1_gradient,
                    W2_gradient,
                    b2_gradient,
                )
                if config.optimizer == "sgd":
                    updates = gradients
                elif config.optimizer == "momentum":
                    for velocity, gradient in zip(velocities, gradients):
                        velocity *= config.momentum
                        velocity += gradient
                    updates = velocities
                else:
                    optimizer_step += 1
                    for first, second, gradient in zip(
                        first_moments, second_moments, gradients
                    ):
                        first *= config.beta1
                        first += (1.0 - config.beta1) * gradient
                        second *= config.beta2
                        second += (1.0 - config.beta2) * np.square(gradient)
                    updates = tuple(
                        (first / (1.0 - config.beta1 ** optimizer_step))
                        / (
                            np.sqrt(second / (1.0 - config.beta2 ** optimizer_step))
                            + config.epsilon
                        )
                        for first, second in zip(first_moments, second_moments)
                    )
                for parameter, update in zip(parameters, updates):
                    parameter -= config.learning_rate * update

            train_logits = self._forward(X_train)[2]
            validation_logits = self._forward(X_validation)[2]
            train_loss = self.binary_cross_entropy(y_train, train_logits)
            validation_loss = self.binary_cross_entropy(
                y_validation, validation_logits
            )
            train_accuracy = float(
                np.mean((self._sigmoid(train_logits) >= 0.5) == y_train)
            )
            validation_accuracy = float(
                np.mean((self._sigmoid(validation_logits) >= 0.5) == y_validation)
            )
            epoch_rows.append(
                {
                    "epoch": float(epoch),
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    "train_accuracy": train_accuracy,
                    "validation_accuracy": validation_accuracy,
                }
            )

            if validation_loss < best_validation_loss - config.min_delta:
                best_validation_loss = validation_loss
                best_epoch = epoch
                best_parameters = (
                    self.W1.copy(),
                    self.b1.copy(),
                    self.W2.copy(),
                    self.b2.copy(),
                )
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= config.patience:
                    stopped_early = epoch < config.max_epochs
                    break

        if best_parameters is None:
            raise RuntimeError("training did not produce a validation checkpoint")
        self.W1, self.b1, self.W2, self.b2 = best_parameters
        return TrainingHistory(
            epochs=tuple(epoch_rows),
            best_epoch=best_epoch,
            stopped_early=stopped_early,
        )
