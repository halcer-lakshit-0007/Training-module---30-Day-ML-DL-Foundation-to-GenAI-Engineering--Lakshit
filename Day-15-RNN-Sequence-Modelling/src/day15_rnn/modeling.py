"""A small one-hidden-layer recurrent network implemented with NumPy."""

from dataclasses import dataclass

import numpy as np

from .config import (
    GRADIENT_CLIP,
    HIDDEN_SIZE,
    LEARNING_RATE,
    RANDOM_STATE,
)


@dataclass(frozen=True)
class TrainingResult:
    epochs: np.ndarray
    train_loss: np.ndarray
    train_accuracy: np.ndarray
    validation_loss: np.ndarray
    validation_accuracy: np.ndarray


@dataclass(frozen=True)
class ExperimentResult:
    shapes: dict
    training: TrainingResult
    majority_validation_accuracy: float
    majority_test_accuracy: float
    rnn_validation_accuracy: float
    rnn_test_accuracy: float
    rnn_validation_loss: float
    rnn_test_loss: float
    test_predictions: np.ndarray
    test_probabilities: np.ndarray


class SimpleRNN:
    def __init__(self, input_size: int = 1, hidden_size: int = HIDDEN_SIZE):
        rng = np.random.default_rng(RANDOM_STATE)
        self.hidden_size = hidden_size
        self.wx = rng.normal(0.0, 0.5, (input_size, hidden_size))
        self.wh = rng.normal(0.0, 0.5, (hidden_size, hidden_size))
        self.bh = np.zeros(hidden_size)
        self.wy = rng.normal(0.0, 0.5, (hidden_size, 1))
        self.by = np.zeros(1)

    @staticmethod
    def _sigmoid(value: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0)))

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x: (batch, time), return hidden states and probabilities."""
        batch_size = x.shape[0]
        h = np.zeros((batch_size, self.hidden_size))
        states = np.zeros((x.shape[1] + 1, batch_size, self.hidden_size))
        for time_index in range(x.shape[1]):
            h = np.tanh(
                x[:, time_index:time_index + 1] @ self.wx
                + h @ self.wh
                + self.bh
            )
            states[time_index + 1] = h
        probability = self._sigmoid(h @ self.wy + self.by).ravel()
        return states, probability

    def loss_and_accuracy(
        self,
        x: np.ndarray,
        y: np.ndarray,
    ) -> tuple[float, float]:
        _, probability = self.forward(x)
        clipped = np.clip(probability, 1e-7, 1.0 - 1e-7)
        loss = float(
            -np.mean(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped))
        )
        accuracy = float(np.mean((probability >= 0.5) == y))
        return loss, accuracy

    def train(
        self,
        x: np.ndarray,
        y: np.ndarray,
        validation_x: np.ndarray,
        validation_y: np.ndarray,
        epochs: int,
        learning_rate: float = LEARNING_RATE,
    ) -> TrainingResult:
        epoch_numbers = []
        train_losses = []
        train_accuracies = []
        validation_losses = []
        validation_accuracies = []
        rng = np.random.default_rng(RANDOM_STATE)

        for epoch in range(epochs):
            order = rng.permutation(len(x))
            for index in order:
                sample_x = x[index:index + 1]
                sample_y = y[index:index + 1]
                states, probability = self.forward(sample_x)

                error = probability - sample_y
                dwy = states[-1].T @ error[:, None]
                dby = error.sum(axis=0, keepdims=True)

                dh = error[:, None] @ self.wy.T
                dwx = np.zeros_like(self.wx)
                dwh = np.zeros_like(self.wh)
                dbh = np.zeros_like(self.bh)

                for time_index in range(sample_x.shape[1], 0, -1):
                    h = states[time_index]
                    h_previous = states[time_index - 1]
                    dh_pre = dh * (1.0 - h * h)
                    dwx += sample_x[:, time_index - 1:time_index].T @ dh_pre
                    dwh += h_previous.T @ dh_pre
                    dbh += dh_pre.sum(axis=0)
                    dh = dh_pre @ self.wh.T

                gradients = [dwx, dwh, dbh, dwy, dby]
                norm = np.sqrt(sum(float(np.sum(g * g)) for g in gradients))
                if norm > GRADIENT_CLIP:
                    scale = GRADIENT_CLIP / norm
                    gradients = [g * scale for g in gradients]
                dwx, dwh, dbh, dwy, dby = gradients

                self.wx -= learning_rate * dwx
                self.wh -= learning_rate * dwh
                self.bh -= learning_rate * dbh
                self.wy -= learning_rate * dwy
                self.by -= learning_rate * dby

            train_loss, train_accuracy = self.loss_and_accuracy(x, y)
            validation_loss, validation_accuracy = self.loss_and_accuracy(
                validation_x,
                validation_y,
            )
            epoch_numbers.append(epoch + 1)
            train_losses.append(train_loss)
            train_accuracies.append(train_accuracy)
            validation_losses.append(validation_loss)
            validation_accuracies.append(validation_accuracy)

        return TrainingResult(
            epochs=np.asarray(epoch_numbers),
            train_loss=np.asarray(train_losses),
            train_accuracy=np.asarray(train_accuracies),
            validation_loss=np.asarray(validation_losses),
            validation_accuracy=np.asarray(validation_accuracies),
        )


def run_experiment(split) -> ExperimentResult:
    majority = int(round(split.train_y.mean()))
    majority_validation_accuracy = float(
        np.mean(split.validation_y == majority)
    )
    majority_test_accuracy = float(np.mean(split.test_y == majority))

    model = SimpleRNN()
    training = model.train(
        split.train_x,
        split.train_y,
        split.validation_x,
        split.validation_y,
        epochs=__import__("day15_rnn.config", fromlist=["EPOCHS"]).EPOCHS,
    )

    _, validation_probabilities = model.forward(split.validation_x)
    _, test_probabilities = model.forward(split.test_x)
    rnn_validation_loss, rnn_validation_accuracy = model.loss_and_accuracy(
        split.validation_x,
        split.validation_y,
    )
    rnn_test_loss, rnn_test_accuracy = model.loss_and_accuracy(
        split.test_x,
        split.test_y,
    )
    test_predictions = (test_probabilities >= 0.5).astype(np.float64)

    return ExperimentResult(
        shapes={
            "train_x": split.train_x.shape,
            "train_y": split.train_y.shape,
            "validation_x": split.validation_x.shape,
            "validation_y": split.validation_y.shape,
            "test_x": split.test_x.shape,
            "test_y": split.test_y.shape,
            "hidden_states": f"(batch, {model.hidden_size}) at final step",
        },
        training=training,
        majority_validation_accuracy=majority_validation_accuracy,
        majority_test_accuracy=majority_test_accuracy,
        rnn_validation_accuracy=rnn_validation_accuracy,
        rnn_test_accuracy=rnn_test_accuracy,
        rnn_validation_loss=rnn_validation_loss,
        rnn_test_loss=rnn_test_loss,
        test_predictions=test_predictions,
        test_probabilities=test_probabilities,
    )
