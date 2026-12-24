"""Evaluation: run representative prompts and record failures."""

from dataclasses import dataclass, field
from typing import Optional

from .config import EVALUATION_PROMPTS
from .inference import GenerationConfig, InferenceResult, generate, load_pipeline


@dataclass(frozen=True)
class EvaluationRecord:
    prompt: str
    result: InferenceResult
    char_count: int
    token_count: int
    failure_type: str = "none"


@dataclass(frozen=True)
class EvaluationResult:
    records: list[EvaluationRecord]
    model_name: str
    failure_count: int
    total_count: int


_FAILURE_PATTERNS = [
    ("empty", lambda r: r.generated_text.strip() == ""),
    ("repetition", lambda r: len(set(r.generated_text.split())) <= 2 and len(r.generated_text) > 10),
    ("hallucination_likely", lambda r: "capital" in r.prompt.lower() and "Paris" not in r.generated_text),
]


def run_evaluation(
    model_name: str = "distilgpt2",
    prompts: Optional[list[str]] = None,
) -> EvaluationResult:
    """Run prompts through the model and record failure modes."""
    pipe = load_pipeline(model_name)
    cfg = GenerationConfig(max_new_tokens=30)

    records: list[EvaluationRecord] = []
    failures = 0

    for prompt in prompts or EVALUATION_PROMPTS:
        result = generate(pipe, prompt, cfg)
        failure_type = "none"
        for name, check in _FAILURE_PATTERNS:
            if check(result):
                failure_type = name
                failures += 1
                break

        records.append(EvaluationRecord(
            prompt=prompt,
            result=result,
            char_count=len(prompt),
            token_count=len(result.full_output.split()),
            failure_type=failure_type,
        ))

    return EvaluationResult(
        records=records,
        model_name=result.model_name if records else "N/A",
        failure_count=failures,
        total_count=len(records),
    )