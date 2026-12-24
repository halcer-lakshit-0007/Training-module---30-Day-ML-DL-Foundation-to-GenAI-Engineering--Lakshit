"""Run the Day 18 LLM experiment and write evidence."""

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .config import EVALUATION_PROMPTS, MODEL_NAME
from .evaluation import run_evaluation
from .inference import GenerationConfig, generate, load_pipeline
from .tokenization import TOKENIZATION_SAMPLES, inspect_tokenization


@dataclass(frozen=True)
class ExperimentResult:
    output_paths: dict[str, Path] = field(default_factory=dict)


def run_experiment(output_dir: Path) -> ExperimentResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    pipe = load_pipeline(MODEL_NAME)

    # --- Task A: Token inspection ---
    token_samples = inspect_tokenization(pipe.tokenizer, TOKENIZATION_SAMPLES)
    token_df = pd.DataFrame([
        {
            "text": s.text,
            "num_characters": s.num_characters,
            "num_tokens": s.num_tokens,
            "ratio": s.ratio,
            "token_ids": str(s.token_ids),
            "tokens": str(s.tokens),
        }
        for s in token_samples
    ])
    token_path = output_dir / "tokenization_samples.csv"
    token_df.to_csv(token_path, index=False)

    # --- Task B: Inference wrapper (controlled generation comparison) ---
    if pipe is not None:
        temp_configs = [
            GenerationConfig(temperature=0.2, max_new_tokens=20),
            GenerationConfig(temperature=0.9, max_new_tokens=20),
            GenerationConfig(temperature=0.7, max_new_tokens=30),
        ]
        control_results = []
        for cfg in temp_configs:
            result = generate(pipe, "Support tickets", cfg)
            control_results.append({
                "temperature": cfg.temperature,
                "max_new_tokens": cfg.max_new_tokens,
                "generated": result.generated_text,
                "full_output": result.full_output,
            })
        control_df = pd.DataFrame(control_results)
        control_path = output_dir / "temperature_comparison.csv"
        control_df.to_csv(control_path, index=False)
    else:
        control_path = output_dir / "temperature_comparison.csv"
        pd.DataFrame([{"temperature": "N/A", "max_new_tokens": 0, "generated": "(pipeline not available)"}]).to_csv(control_path, index=False)

    # --- Task C: Evaluation ---
    eval_result = run_evaluation(MODEL_NAME, EVALUATION_PROMPTS)
    eval_df = pd.DataFrame([
        {
            "prompt": r.prompt,
            "generated_text": r.result.generated_text,
            "char_count": r.char_count,
            "token_count": r.token_count,
            "failure_type": r.failure_type,
        }
        for r in eval_result.records
    ])
    eval_path = output_dir / "evaluation_results.csv"
    eval_df.to_csv(eval_path, index=False)

    # --- Report ---
    model_available = pipe is not None
    model_section = (
        f"**Model**: {MODEL_NAME}\n\n"
        f"**Parameters**: 81.9M (DistilGPT-2)\n"
        f"**Context window**: 1024 tokens\n"
        f"**Vocabulary**: 50257 tokens\n"
        if model_available
        else f"**Model**: {MODEL_NAME} (pipeline not available at runtime)\n"
    )

    safety_section = (
        "## Safety and reliability\n\n"
        "- **Hallucinations**: LLMs can generate fluent but factually wrong answers. "
        "Evaluation outputs should be verified against external sources.\n"
        "- **Prompt injection**: Untrusted input in prompts can override instructions. "
        "Always separate system prompts from user-supplied text.\n"
        "- **Privacy**: Generated text may memorise training data. Never input personal "
        "or sensitive data without safeguards.\n"
        "- **Grounding**: Use retrieval-augmented generation (RAG) to ground outputs "
        "in verified context rather than relying on parametric knowledge alone.\n"
        "- **Cherry-picking**: Single examples do not represent overall quality. "
        "Report systematic evaluations, not best-case outputs.\n"
    )

    report = (
        "# Day 18: GenAI & LLM Fundamentals\n\n"
        "## Model and tokenizer\n\n"
        f"{model_section}\n"
        "## Tokenization\n\n"
        "Tokenization splits text into subword units (BPE for GPT-2). Character count "
        "and token count differ because common words are single tokens while rare or "
        "unknown words are split into multiple tokens.\n\n"
        f"**Samples**: see `{token_path.name}`\n\n"
        "## Inference controls\n\n"
        "- **Temperature**: Lower values (0.2) produce more deterministic output; "
        "higher values (0.9) increase diversity but also risk incoherence.\n"
        "- **Top-p (nucleus sampling)**: Only tokens whose cumulative probability "
        "reaches `p` are considered. A lower `p` reduces randomness.\n"
        "- **Max new tokens**: Caps output length but does not control quality.\n"
        "- **Do sample**: When False, the model always picks the most likely token "
        "(greedy decoding), which can produce repetitive text.\n\n"
        f"See `{control_path.name}` for temperature comparison.\n\n"
        "## Evaluation\n\n"
        f"Evaluated {eval_result.total_count} prompts. "
        f"Detected {eval_result.failure_count} failure(s).\n\n"
        "Failure modes checked: empty output, repetition, and hallucination-likely "
        "(factual claims that may be incorrect).\n\n"
        "**Limitations**:\n"
        "- A small model (DistilGPT-2) has limited knowledge and coherence.\n"
        "- Automatic failure detection is heuristic and may miss or misclassify.\n"
        "- Outputs are not cherry-picked; all evaluation records are included.\n\n"
        f"{safety_section}\n"
        "## Trade-offs\n\n"
        "| Setting | Low value | High value |\n"
        "|---|---|---|\n"
        "| Temperature | Deterministic, repetitive | Diverse, may be incoherent |\n"
        "| Top-p | Focused, predictable | Broad, creative |\n"
        "| Max tokens | Short output | Long output, higher cost |\n"
        "| Do sample (False) | Greedy, safe | Diverse, varied |\n"
    )
    report_path = output_dir / "experiment_report.md"
    report_path.write_text(report, encoding="utf-8")

    return ExperimentResult(output_paths={
        "tokenization_samples.csv": token_path,
        "temperature_comparison.csv": control_path,
        "evaluation_results.csv": eval_path,
        "experiment_report.md": report_path,
    })