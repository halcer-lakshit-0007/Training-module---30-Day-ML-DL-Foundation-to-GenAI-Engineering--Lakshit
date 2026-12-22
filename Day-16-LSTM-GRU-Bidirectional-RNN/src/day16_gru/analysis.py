"""Run the Day 16 experiment and write evidence."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import EPOCHS, HIDDEN_SIZE, WINDOW_SIZE
from .data import make_text_split
from .modeling import GRUNextToken


@dataclass(frozen=True)
class ExperimentResult:
    vocabulary_size: int
    split_sizes: dict[str, int]
    validation_perplexity: float
    test_perplexity: float
    output_paths: dict[str, Path]


def perplexity(model: GRUNextToken, x: np.ndarray, y: np.ndarray) -> float:
    loss, _ = model.loss_and_accuracy(x, y)
    return float(np.exp(min(loss, 20.0)))


def run_experiment(output_dir: Path) -> ExperimentResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    split = make_text_split(window_size=WINDOW_SIZE)

    model = GRUNextToken(vocab_size=split.vocab.size, hidden_size=HIDDEN_SIZE)
    training = model.train(
        split.train_x,
        split.train_y,
        split.validation_x,
        split.validation_y,
        epochs=EPOCHS,
    )

    train_loss, train_accuracy = model.loss_and_accuracy(split.train_x, split.train_y)
    validation_loss, validation_accuracy = model.loss_and_accuracy(
        split.validation_x,
        split.validation_y,
    )
    test_loss, test_accuracy = model.loss_and_accuracy(split.test_x, split.test_y)
    validation_perplexity = perplexity(model, split.validation_x, split.validation_y)
    test_perplexity = perplexity(model, split.test_x, split.test_y)

    prompt = split.vocab.encode("Support tickets ")
    generated_ids = model.generate(prompt, length=60)
    generated = split.vocab.decode(generated_ids)

    history_path = output_dir / "training_history.csv"
    pd.DataFrame({
        "epoch": training.epochs,
        "train_loss": training.train_loss,
        "validation_loss": training.validation_loss,
        "train_accuracy": training.train_accuracy,
        "validation_accuracy": training.validation_accuracy,
    }).to_csv(history_path, index=False)

    shape_path = output_dir / "tensor_shapes.csv"
    _, probabilities = model.forward(split.train_x[:2])
    pd.DataFrame([
        {"tensor": "train_x", "shape": str(split.train_x.shape)},
        {"tensor": "train_y", "shape": str(split.train_y.shape)},
        {"tensor": "validation_x", "shape": str(split.validation_x.shape)},
        {"tensor": "validation_y", "shape": str(split.validation_y.shape)},
        {"tensor": "test_x", "shape": str(split.test_x.shape)},
        {"tensor": "test_y", "shape": str(split.test_y.shape)},
        {"tensor": "probabilities", "shape": str(probabilities.shape)},
    ]).to_csv(shape_path, index=False)

    metrics_path = output_dir / "model_metrics.csv"
    pd.DataFrame([
        {
            "model": "NumPy GRU",
            "window_size": WINDOW_SIZE,
            "hidden_size": HIDDEN_SIZE,
            "vocabulary_size": split.vocab.size,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "validation_perplexity": validation_perplexity,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "test_perplexity": test_perplexity,
        },
    ]).to_csv(metrics_path, index=False)

    samples_path = output_dir / "generated_samples.txt"
    samples_path.write_text(
        "Prompt: Support tickets \n"
        f"Generated: {generated}\n\n"
        "Interpretation: Samples are model likelihood output, not verified facts.\n",
        encoding="utf-8",
    )

    report_path = output_dir / "experiment_report.md"
    report_path.write_text(
        "# Day 16: LSTM, GRU & Bidirectional RNN\n\n"
        "## Data and alignment\n\n"
        f"- Character vocabulary size: {split.vocab.size}\n"
        f"- Window size: {WINDOW_SIZE}\n"
        f"- Corpus characters: {split.corpus_length}\n"
        "- Split: 70% train, 15% validation, 15% test by contiguous character position.\n"
        "- Each target is `input[position + 1]`; no token target is shifted across windows.\n\n"
        "## Model\n\n"
        "- NumPy character-level GRU with 32 hidden units.\n"
        "- Reset gate controls candidate-history influence; update gate mixes candidate with old state.\n"
        "- Adam optimizer, 25 epochs, batches of 64, and gradient clipping.\n"
        "- Teacher forcing is used during training: the true target text supplies the sequence labels, "
        "while generated text is used for free-running samples.\n\n"
        "## Results\n\n"
        f"- Validation accuracy: {validation_accuracy:.3f}\n"
        f"- Validation perplexity: {validation_perplexity:.3f}\n"
        f"- Test accuracy: {test_accuracy:.3f}\n"
        f"- Test perplexity: {test_perplexity:.3f}\n\n"
        "Perplexity is a probability-calibration metric. Next-token accuracy alone does not measure "
        "grammar, factuality, usefulness, or fluency.\n\n"
        "## Bidirectional limitation\n\n"
        "A bidirectional model sees both past and future tokens. It is appropriate for whole-sequence "
        "offline tasks such as named-entity labeling or document classification. It is inappropriate "
        "for causal real-time next-token prediction if the backward pass receives tokens that have not "
        "yet been observed, because that creates future-information leakage.\n\n"
        "## Generated sample\n\n"
        f"`Support tickets {generated}`\n\n"
        "Generated text is a stochastic prediction and must be interpreted cautiously.\n",
        encoding="utf-8",
    )

    output_paths = {
        "training_history.csv": history_path,
        "tensor_shapes.csv": shape_path,
        "model_metrics.csv": metrics_path,
        "generated_samples.txt": samples_path,
        "experiment_report.md": report_path,
    }
    return ExperimentResult(
        vocabulary_size=split.vocab.size,
        split_sizes={
            "train": len(split.train_x),
            "validation": len(split.validation_x),
            "test": len(split.test_x),
        },
        validation_perplexity=validation_perplexity,
        test_perplexity=test_perplexity,
        output_paths=output_paths,
    )
