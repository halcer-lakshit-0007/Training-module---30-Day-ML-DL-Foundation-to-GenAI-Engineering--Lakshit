"""The predeclared Day 12 experiment matrix."""

from dataclasses import dataclass
from typing import Tuple

from ann_fundamentals.config import TrainingConfig

SEEDS = (42, 43, 44)
BATCH_SIZE = 32
HIDDEN_UNITS = 16
MAX_EPOCHS = 250
PATIENCE = 25
MIN_DELTA = 1e-5


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    optimizer: str
    learning_rate: float
    changed_factor: str
    hypothesis: str


EXPERIMENTS: Tuple[ExperimentConfig, ...] = (
    ExperimentConfig(
        "sgd_reference_lr_0_03",
        "sgd",
        0.03,
        "reference",
        "The Day 11 baseline provides the control for all comparisons.",
    ),
    ExperimentConfig(
        "momentum_sgd_lr_0_03",
        "momentum",
        0.03,
        "optimizer",
        "Momentum may accelerate progress along consistent gradient directions.",
    ),
    ExperimentConfig(
        "adam_lr_0_03",
        "adam",
        0.03,
        "optimizer",
        "Adaptive per-parameter steps may improve convergence, but this learning rate may be too aggressive for Adam.",
    ),
    ExperimentConfig(
        "sgd_lower_lr_0_01",
        "sgd",
        0.01,
        "learning rate",
        "A lower rate may make updates steadier but may underfit within the epoch budget.",
    ),
    ExperimentConfig(
        "sgd_higher_lr_0_1",
        "sgd",
        0.1,
        "learning rate",
        "A higher rate may reach a good region faster or overshoot and destabilize validation loss.",
    ),
)


def training_config(experiment: ExperimentConfig, seed: int) -> TrainingConfig:
    return TrainingConfig(
        seed=seed,
        hidden_units=HIDDEN_UNITS,
        learning_rate=experiment.learning_rate,
        optimizer=experiment.optimizer,
        batch_size=BATCH_SIZE,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        min_delta=MIN_DELTA,
    )
