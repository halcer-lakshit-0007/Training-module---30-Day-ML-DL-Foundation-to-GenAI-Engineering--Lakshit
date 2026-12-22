"""A small NumPy GRU for character next-token prediction."""

from dataclasses import dataclass
from typing import List, Tuple, Union

import numpy as np

from .config import BATCH_SIZE, EPOCHS, HIDDEN_SIZE, LEARNING_RATE, RANDOM_STATE


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-values))


@dataclass
class TrainingResult:
    epochs: np.ndarray
    train_loss: np.ndarray
    validation_loss: np.ndarray
    train_accuracy: np.ndarray
    validation_accuracy: np.ndarray


class GRUNextToken:
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = HIDDEN_SIZE,
        learning_rate: float = LEARNING_RATE,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        rng = np.random.default_rng(random_state)
        scale = 0.1
        self.parameters = {
            "Wxz": rng.normal(0, scale, (vocab_size, hidden_size)),
            "Whz": rng.normal(0, scale, (hidden_size, hidden_size)),
            "bz": np.zeros(hidden_size),
            "Wxr": rng.normal(0, scale, (vocab_size, hidden_size)),
            "Whr": rng.normal(0, scale, (hidden_size, hidden_size)),
            "br": np.zeros(hidden_size),
            "Wxn": rng.normal(0, scale, (vocab_size, hidden_size)),
            "Whn": rng.normal(0, scale, (hidden_size, hidden_size)),
            "bn": np.zeros(hidden_size),
            "Why": rng.normal(0, scale, (hidden_size, vocab_size)),
            "by": np.zeros(vocab_size),
        }
        self.vocab_size = vocab_size
        self.adam_m = {name: np.zeros_like(value) for name, value in self.parameters.items()}
        self.adam_v = {name: np.zeros_like(value) for name, value in self.parameters.items()}
        self.adam_step = 0

    def forward(
        self,
        x: np.ndarray,
        return_cache: bool = False,
    ) -> Union[
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray, List[dict[str, np.ndarray]]],
    ]:
        batch_size, time_steps = x.shape
        hidden = np.zeros((batch_size, self.hidden_size), dtype=np.float64)
        hidden_states = np.zeros((time_steps + 1, batch_size, self.hidden_size), dtype=np.float64)
        logits = np.zeros((batch_size, time_steps, self.vocab_size), dtype=np.float64)
        cache: list[dict[str, np.ndarray]] = []

        for time in range(time_steps):
            x_batch = np.eye(self.vocab_size, dtype=np.float64)[x[:, time]]
            z = sigmoid(x_batch @ self.parameters["Wxz"] + hidden @ self.parameters["Whz"] + self.parameters["bz"])
            r = sigmoid(x_batch @ self.parameters["Wxr"] + hidden @ self.parameters["Whr"] + self.parameters["br"])
            candidate = np.tanh(
                x_batch @ self.parameters["Wxn"]
                + (r * hidden) @ self.parameters["Whn"]
                + self.parameters["bn"]
            )
            previous_hidden = hidden
            hidden = z * previous_hidden + (1.0 - z) * candidate
            hidden_states[time + 1] = hidden
            logits[:, time] = hidden @ self.parameters["Why"] + self.parameters["by"]
            if return_cache:
                cache.append({
                    "x": x_batch,
                    "hprev": previous_hidden,
                    "z": z,
                    "r": r,
                    "n": candidate,
                    "h": hidden,
                })

        logits -= logits.max(axis=2, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=2, keepdims=True)
        if return_cache:
            return hidden_states, probabilities, cache
        return hidden_states, probabilities

    def loss_and_accuracy(
        self,
        x: np.ndarray,
        y: np.ndarray,
    ) -> tuple[float, float]:
        _, probabilities = self.forward(x)
        batch_size, time_steps = y.shape
        chosen = probabilities[np.arange(batch_size)[:, None], np.arange(time_steps)[None, :], y]
        loss = float(-np.log(np.clip(chosen, 1e-12, 1.0)).mean())
        accuracy = float((probabilities.argmax(axis=2) == y).mean())
        return loss, accuracy

    def backward(
        self,
        y: np.ndarray,
        probabilities: np.ndarray,
        cache: list[dict[str, np.ndarray]],
    ) -> dict[str, np.ndarray]:
        batch_size, time_steps = y.shape
        gradients = {name: np.zeros_like(value) for name, value in self.parameters.items()}
        dh = np.zeros((batch_size, self.hidden_size), dtype=np.float64)

        for time in reversed(range(time_steps)):
            state = cache[time]
            dy = probabilities[:, time].copy()
            dy[np.arange(batch_size), y[:, time]] -= 1.0
            dy /= batch_size * time_steps

            gradients["Why"] += state["h"].T @ dy
            gradients["by"] += dy.sum(axis=0)
            dh_total = dh + dy @ self.parameters["Why"].T

            z, r, candidate = state["z"], state["r"], state["n"]
            hprev = state["hprev"]
            dn = dh_total * (1.0 - z)
            dz = dh_total * (hprev - candidate)

            da_n = dn * (1.0 - candidate * candidate)
            gradients["Wxn"] += state["x"].T @ da_n
            gradients["Whn"] += (r * hprev).T @ da_n
            gradients["bn"] += da_n.sum(axis=0)

            dr = (da_n @ self.parameters["Whn"].T) * hprev
            da_r = dr * r * (1.0 - r)
            gradients["Wxr"] += state["x"].T @ da_r
            gradients["Whr"] += hprev.T @ da_r
            gradients["br"] += da_r.sum(axis=0)

            da_z = dz * z * (1.0 - z)
            gradients["Wxz"] += state["x"].T @ da_z
            gradients["Whz"] += hprev.T @ da_z
            gradients["bz"] += da_z.sum(axis=0)

            dh = (
                dh_total * z
                + da_z @ self.parameters["Whz"].T
                + da_r @ self.parameters["Whr"].T
                + (da_n @ self.parameters["Whn"].T) * r
            )

        norm = np.sqrt(sum(float(np.sum(gradient * gradient)) for gradient in gradients.values()))
        if norm > 5.0:
            scale = 5.0 / (norm + 1e-12)
            gradients = {name: gradient * scale for name, gradient in gradients.items()}
        return gradients

    def apply_gradients(self, gradients: dict[str, np.ndarray]) -> None:
        self.adam_step += 1
        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        for name, gradient in gradients.items():
            self.adam_m[name] = beta1 * self.adam_m[name] + (1.0 - beta1) * gradient
            self.adam_v[name] = beta2 * self.adam_v[name] + (1.0 - beta2) * (gradient * gradient)
            m_hat = self.adam_m[name] / (1.0 - beta1 ** self.adam_step)
            v_hat = self.adam_v[name] / (1.0 - beta2 ** self.adam_step)
            self.parameters[name] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)

    def train(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        validation_x: np.ndarray,
        validation_y: np.ndarray,
        epochs: int = EPOCHS,
        batch_size: int = BATCH_SIZE,
    ) -> TrainingResult:
        rng = np.random.default_rng(RANDOM_STATE)
        epoch_history: list[int] = []
        train_losses: list[float] = []
        validation_losses: list[float] = []
        train_accuracies: list[float] = []
        validation_accuracies: list[float] = []

        for epoch in range(epochs):
            order = rng.permutation(len(train_x))
            for start in range(0, len(train_x), batch_size):
                indices = order[start:start + batch_size]
                _, probabilities, cache = self.forward(train_x[indices], return_cache=True)
                gradients = self.backward(train_y[indices], probabilities, cache)
                self.apply_gradients(gradients)

            train_loss, train_accuracy = self.loss_and_accuracy(train_x, train_y)
            validation_loss, validation_accuracy = self.loss_and_accuracy(validation_x, validation_y)
            epoch_history.append(epoch + 1)
            train_losses.append(train_loss)
            validation_losses.append(validation_loss)
            train_accuracies.append(train_accuracy)
            validation_accuracies.append(validation_accuracy)

        return TrainingResult(
            epochs=np.array(epoch_history),
            train_loss=np.array(train_losses),
            validation_loss=np.array(validation_losses),
            train_accuracy=np.array(train_accuracies),
            validation_accuracy=np.array(validation_accuracies),
        )

    def generate(self, prompt: np.ndarray, length: int, seed: int = RANDOM_STATE) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if len(prompt) == 0:
            raise ValueError("The prompt must contain at least one token.")
        context = prompt.copy()
        generated = []
        for _ in range(length):
            _, probabilities = self.forward(context[-12:, None].T)
            probabilities = probabilities[0, -1]
            next_id = int(rng.choice(self.vocab_size, p=probabilities))
            generated.append(next_id)
            context = np.append(context, next_id)
        return np.array(generated, dtype=np.int64)
