"""Run the Day 17 attention walkthrough and write evidence."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .attention import (
    AttentionTrace,
    MultiHeadAttention,
    causal_mask,
    scaled_dot_product_attention,
    single_head_trace,
)
from .config import D_K, D_MODEL, D_V, NUM_HEADS, SEQ_LEN
from .pretrained import load_pretrained_and_generate


@dataclass(frozen=True)
class ExperimentResult:
    output_paths: dict[str, Path]


def _trace_dataframe(trace: AttentionTrace) -> pd.DataFrame:
    return pd.DataFrame([
        {"tensor": "queries", "shape": str(trace.queries.shape)},
        {"tensor": "keys", "shape": str(trace.keys.shape)},
        {"tensor": "values", "shape": str(trace.values.shape)},
        {"tensor": "scores", "shape": str(trace.scores.shape)},
        {"tensor": "attention_weights", "shape": str(trace.weights.shape)},
        {"tensor": "output", "shape": str(trace.output.shape)},
    ])


def run_experiment(output_dir: Path) -> ExperimentResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(17)

    # --- Task A: Single-head trace ---
    trace = single_head_trace(SEQ_LEN, D_K, D_V)
    trace_df = _trace_dataframe(trace)
    trace_df.to_csv(output_dir / "attention_shapes.csv", index=False)

    # --- Task B: Multi-head with causal mask ---
    batch_size = 2
    mha = MultiHeadAttention(D_MODEL, NUM_HEADS)
    x = rng.normal(0, 1, (batch_size, SEQ_LEN, D_MODEL))
    causal_mask_4d = causal_mask(SEQ_LEN)[None, None, :, :]
    mha_out, mha_weights = mha.forward(x, mask=causal_mask_4d)

    mha_df = pd.DataFrame([
        {"tensor": "mha_input", "shape": str(x.shape)},
        {"tensor": "mha_output", "shape": str(mha_out.shape)},
        {"tensor": "mha_weights", "shape": str(mha_weights.shape)},
    ])
    mha_df.to_csv(output_dir / "mha_shapes.csv", index=False)

    # --- Task C: Bidirectional (no mask) ---
    _, bidir_weights = mha.forward(x)
    bidir_df = pd.DataFrame([
        {"tensor": "bidirectional_weights", "shape": str(bidir_weights.shape)},
        {"weight_sample": str(bidir_weights[0, 0, :3, :3].tolist())},
    ])
    bidir_df.to_csv(output_dir / "bidirectional_weights.csv", index=False)

    # --- Pretrained inference ---
    pretrained = load_pretrained_and_generate()

    pretrained_info = pd.DataFrame([
        {"property": "model_name", "value": pretrained.model_name},
        {"property": "model_class", "value": pretrained.model_class},
        {"property": "num_parameters", "value": str(pretrained.num_parameters)},
        {"property": "max_length", "value": str(pretrained.max_length)},
        {"property": "vocabulary_size", "value": str(pretrained.vocabulary_size)},
        {"property": "sample_input", "value": pretrained.sample_input},
        {"property": "sample_output", "value": pretrained.sample_output},
    ])
    pretrained_info.to_csv(output_dir / "pretrained_info.csv", index=False)

    # --- Report ---
    has_transformers = pretrained.num_parameters is not None
    model_section = (
        f"Pretrained model: **{pretrained.model_name}** "
        f"({pretrained.model_class}, "
        f"{_fmt_params(pretrained.num_parameters)} parameters, "
        f"vocab size {pretrained.vocabulary_size})\n\n"
        f"Sample input: `{pretrained.sample_input}`\n\n"
        f"Sample output: `{pretrained.sample_output}`\n"
        if has_transformers
        else "Pretrained model: transformers package not available at run time.\n"
    )

    report = (
        "# Day 17: Transformers & Attention\n\n"
        "## Scaled dot-product attention trace\n\n"
        f"Sequence length {SEQ_LEN}, d_k={D_K}, d_v={D_V}\n\n"
        "```\n"
        f"{trace.shape_notes}\n"
        "```\n\n"
        "### Causal masking\n\n"
        "Causal masking sets future positions to `-inf` before softmax, "
        "so each token only attends to itself and earlier positions. "
        "This is used in decoder-only autoregressive models.\n\n"
        "### Bidirectional attention\n\n"
        "Without a mask, every token can attend to every other token "
        "(past and future). This is used in encoder-only models like BERT "
        "and in the encoder block of encoder-decoder architectures.\n\n"
        "## Multi-head attention\n\n"
        f"{NUM_HEADS} heads, d_model={D_MODEL}, d_k={D_MODEL // NUM_HEADS}\n"
        f"MHA input: {x.shape}\n"
        f"MHA output: {mha_out.shape}\n"
        f"MHA weights (causal): {mha_weights.shape}\n\n"
        "## Pretrained inference\n\n"
        f"{model_section}\n"
        "## Trade-offs: Attention vs Recurrence\n\n"
        "| Property | Attention | Recurrence |\n"
        "|---|---|---|\n"
        "| Context | Any pair of positions directly | Compressed through hidden state |\n"
        "| Parallel | Yes (all positions) | Sequential (step by step) |\n"
        "| Compute cost | $O(n^2 \\cdot d)$ per layer | $O(n \\cdot d^2)$ per step |\n"
        "| Long sequences | Expensive quadratic cost | Linear per step, but hidden state may forget |\n"
        "| Position info | Needs explicit encoding | Inherent in ordering |\n\n"
        "Attention scales quadratically with sequence length, which makes it "
        "expensive for long sequences. Recurrence scales linearly per time step "
        "but cannot be parallelised across positions.\n"
    )
    (output_dir / "experiment_report.md").write_text(report, encoding="utf-8")

    return ExperimentResult(
        output_paths={
            "attention_shapes.csv": output_dir / "attention_shapes.csv",
            "mha_shapes.csv": output_dir / "mha_shapes.csv",
            "bidirectional_weights.csv": output_dir / "bidirectional_weights.csv",
            "pretrained_info.csv": output_dir / "pretrained_info.csv",
            "experiment_report.md": output_dir / "experiment_report.md",
        },
    )


def _fmt_params(n: Optional[int]) -> str:
    if n is None:
        return "N/A"
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    return f"{n / 1_000_000:.1f}M"