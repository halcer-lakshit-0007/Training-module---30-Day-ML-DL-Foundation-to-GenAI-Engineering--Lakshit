"""Write experiment CSV and Markdown evidence."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    EPOCHS,
    GRADIENT_CLIP,
    HIDDEN_SIZE,
    LEARNING_RATE,
    RANDOM_STATE,
    SEQUENCE_LENGTH,
)


@dataclass(frozen=True)
class RunResult:
    output_paths: dict
    split_sizes: dict
    rnn_test_accuracy: float


def write_experiment(output_dir: Path, split, experiment) -> RunResult:
    output_dir.mkdir(parents=True, exist_ok=True)

    epoch_rows = [
        {
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "train_accuracy": float(train_accuracy),
            "validation_loss": float(validation_loss),
            "validation_accuracy": float(validation_accuracy),
        }
        for epoch, train_loss, train_accuracy, validation_loss, validation_accuracy
        in zip(
            experiment.training.epochs,
            experiment.training.train_loss,
            experiment.training.train_accuracy,
            experiment.training.validation_loss,
            experiment.training.validation_accuracy,
        )
    ]
    epoch_df = pd.DataFrame(epoch_rows)
    epoch_df.to_csv(output_dir / "training_history.csv", index=False)

    metric_df = pd.DataFrame([
        {
            "model": "most_frequent",
            "split": "validation",
            "accuracy": experiment.majority_validation_accuracy,
        },
        {
            "model": "most_frequent",
            "split": "test",
            "accuracy": experiment.majority_test_accuracy,
        },
        {
            "model": "simple_rnn",
            "split": "validation",
            "accuracy": experiment.rnn_validation_accuracy,
            "loss": experiment.rnn_validation_loss,
        },
        {
            "model": "simple_rnn",
            "split": "test",
            "accuracy": experiment.rnn_test_accuracy,
            "loss": experiment.rnn_test_loss,
        },
    ])
    metric_df.to_csv(output_dir / "model_metrics.csv", index=False)

    shape_df = pd.DataFrame([
        {"tensor": name, "shape": str(value)}
        for name, value in experiment.shapes.items()
    ])
    shape_df.to_csv(output_dir / "tensor_shapes.csv", index=False)

    test_rows = []
    for position, (sequence_id, sequence, actual, probability, predicted) in enumerate(zip(
        split.test_ids,
        split.test_x,
        split.test_y,
        experiment.test_probabilities,
        experiment.test_predictions,
    ), start=1):
        test_rows.append({
            "row": position,
            "sequence_id": int(sequence_id),
            "sequence": "".join(str(int(value)) for value in sequence),
            "actual": int(actual),
            "probability": float(probability),
            "predicted": int(predicted),
            "correct": bool(int(actual) == int(predicted)),
        })
    predictions_df = pd.DataFrame(test_rows)
    predictions_df.to_csv(output_dir / "test_predictions.csv", index=False)

    report_path = output_dir / "experiment_report.md"
    report_path.write_text(
        f"""# Day 15 RNN Experiment Report

## Task

Binary sequence classification: for a length-{SEQUENCE_LENGTH} binary sequence,
predict whether it contains an odd number of ones. This is a toy long-range
dependency task: the target depends on every time step, not one position.

## Alignment and split

The input and target arrays align by row. The label is calculated as
`sum(sequence) mod 2`. The fixed random permutation divides the generated,
independent sequences into train ({len(split.train_x)}), validation
({len(split.validation_x)}), and test ({len(split.test_x)}). There are no
overlapping windows, reused rows, or chronological cross-row leakage.

## Tensor shapes

{chr(10).join(f"- `{name}`: `{value}`" for name, value in experiment.shapes.items())}

- Each recurrent step uses `x[t]` shaped `(batch, 1)` and hidden state
  `(batch, {HIDDEN_SIZE})`.
- Shared `Wx`, `Wh`, and `bh` weights are reused at every time step.
- The network uses the final hidden state for one binary output.

## Training

- RNN: one tanh recurrent hidden layer with `{HIDDEN_SIZE}` units
- Epochs: `{EPOCHS}`
- Learning rate: `{LEARNING_RATE}`
- Gradient clipping norm: `{GRADIENT_CLIP}`
- Seed: `{RANDOM_STATE}`

The run trained on train only and selected no hyperparameters from test.
The validation and test partitions do not update weights.

| Model | Split | Accuracy | Loss |
|---|---|---:|---:|
| Most frequent | validation | {experiment.majority_validation_accuracy:.3f} | - |
| Most frequent | test | {experiment.majority_test_accuracy:.3f} | - |
| Simple RNN | validation | {experiment.rnn_validation_accuracy:.3f} | {experiment.rnn_validation_loss:.3f} |
| Simple RNN | test | {experiment.rnn_test_accuracy:.3f} | {experiment.rnn_test_loss:.3f} |

Actual final-epoch training and validation curves are in
`training_history.csv`. Test probabilities and predictions are in
`test_predictions.csv`.

## Limitations

Basic tanh RNNs can lose information about early time steps because
backpropagated gradients are repeatedly multiplied through recurrent weights.
This is a 16-step parity task, yet it can still be difficult to learn reliably;
a simple RNN may converge slowly or converge to weak baseline-like behavior.
Exploding gradients are controlled by global-norm clipping, but clipping does
not solve vanishing gradients or create long-term memory. Future work would
compare LSTM/GRU or a direct feature baseline with the same split.

## Compute constraints

This experiment runs on CPU using NumPy and 1,200 small sequences. It does not
require a GPU or deep-learning framework. Runtime depends on CPU and installed
BLAS; no GPU throughput is assumed.
""",
        encoding="utf-8",
    )

    paths = {
        "training_history.csv": output_dir / "training_history.csv",
        "model_metrics.csv": output_dir / "model_metrics.csv",
        "tensor_shapes.csv": output_dir / "tensor_shapes.csv",
        "test_predictions.csv": output_dir / "test_predictions.csv",
        "experiment_report.md": report_path,
    }
    return RunResult(
        output_paths=paths,
        split_sizes={
            "train": len(split.train_x),
            "validation": len(split.validation_x),
            "test": len(split.test_x),
        },
        rnn_test_accuracy=float(experiment.rnn_test_accuracy),
    )
