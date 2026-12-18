"""Fixed data protocol and training settings for the Day 13 exercise."""

from dataclasses import dataclass
from typing import Tuple

from ann_fundamentals.config import TrainingConfig

SEEDS: Tuple[int, ...] = (42, 43, 44)
HIDDEN_UNITS = 16
SOURCE_BATCH_SIZE = 32
TARGET_BATCH_SIZE = 8
MAX_EPOCHS = 160
PATIENCE = 20
MIN_DELTA = 1e-5
SOURCE_TASK_NAME = "odd_vs_even"
TARGET_TASK_NAME = "digit_8_vs_digit_0"


@dataclass(frozen=True)
class Strategy:
    name: str
    train_hidden_layer: bool
    uses_pretrained_hidden: bool
    description: str


STRATEGIES = (
    Strategy(
        "scratch",
        train_hidden_layer=True,
        uses_pretrained_hidden=False,
        description="Random initialization; train the full ANN on target labels.",
    ),
    Strategy(
        "frozen_features",
        train_hidden_layer=False,
        uses_pretrained_hidden=True,
        description="Copy the even/odd hidden layer, freeze it, and train a new target output layer.",
    ),
    Strategy(
        "fine_tuning",
        train_hidden_layer=True,
        uses_pretrained_hidden=True,
        description="Copy the even/odd hidden layer and update it with target labels.",
    ),
)


def training_config(
    seed: int,
    *,
    target: bool,
    train_hidden_layer: bool = True,
) -> TrainingConfig:
    return TrainingConfig(
        seed=seed,
        hidden_units=HIDDEN_UNITS,
        learning_rate=0.03,
        train_hidden_layer=train_hidden_layer,
        batch_size=TARGET_BATCH_SIZE if target else SOURCE_BATCH_SIZE,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        min_delta=MIN_DELTA,
    )
