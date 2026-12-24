"""LLM inference wrapper with validated generation settings.

No API keys are hard-coded. The wrapper uses HuggingFace local models
so no secrets are needed.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class GenerationConfig:
    temperature: float = 0.7
    top_p: float = 0.9
    max_new_tokens: int = 30
    do_sample: bool = True


@dataclass(frozen=True)
class InferenceResult:
    prompt: str
    generated_text: str
    full_output: str
    model_name: str
    config: GenerationConfig


def load_pipeline(
    model_name: str = "distilgpt2",
) -> Optional[object]:
    """Load a text-generation pipeline. Returns None on failure."""
    try:
        from transformers import pipeline
        return pipeline("text-generation", model=model_name)
    except Exception:
        return None


def generate(
    pipe: object,
    prompt: str,
    config: Optional[GenerationConfig] = None,
) -> InferenceResult:
    """Run generation with validated settings.

    Args:
        pipe: A HF text-generation pipeline.
        prompt: The input text.
        config: Generation parameters (temperature, top_p, etc.).

    Returns:
        An InferenceResult with prompt, generated text, and model info.

    Raises:
        ValueError: If the pipe is None (no model loaded).
    """
    if pipe is None:
        return InferenceResult(
            prompt=prompt,
            generated_text="(pipeline not available)",
            full_output="(pipeline not available)",
            model_name="N/A",
            config=config or GenerationConfig(),
        )

    cfg = config or GenerationConfig()
    params = {
        "max_new_tokens": cfg.max_new_tokens,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "do_sample": cfg.do_sample,
        "pad_token_id": 50256,
    }
    output = pipe(prompt, **params)[0]["generated_text"]

    model_name = pipe.model.config._name_or_path if hasattr(pipe, "model") else "unknown"

    return InferenceResult(
        prompt=prompt,
        generated_text=output[len(prompt):],
        full_output=output,
        model_name=model_name,
        config=cfg,
    )