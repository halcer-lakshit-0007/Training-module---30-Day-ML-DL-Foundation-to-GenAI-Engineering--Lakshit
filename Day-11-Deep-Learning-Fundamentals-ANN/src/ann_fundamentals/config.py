"""Reproducible training and split settings."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    test_fraction: float = 0.2
    validation_fraction: float = 0.2
    hidden_units: int = 16
    learning_rate: float = 0.03
    batch_size: int = 32
    max_epochs: int = 250
    patience: int = 25
    min_delta: float = 1e-5

    def __post_init__(self):
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError("test_fraction must be between 0 and 1")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between 0 and 1")
        if self.test_fraction + self.validation_fraction >= 1.0:
            raise ValueError("train fraction must be greater than zero")
        if self.hidden_units < 1:
            raise ValueError("hidden_units must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.max_epochs < 1:
            raise ValueError("max_epochs must be positive")
        if self.patience < 1:
            raise ValueError("patience must be positive")
        if self.min_delta < 0.0:
            raise ValueError("min_delta must be non-negative")
