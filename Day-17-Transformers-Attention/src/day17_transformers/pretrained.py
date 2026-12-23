"""Pretrained Transformer inference wrapper."""

from dataclasses import dataclass
from typing import Optional

from .config import PRETRAINED_MAX_LENGTH, PRETRAINED_MODEL


@dataclass(frozen=True)
class PretrainedInfo:
    model_name: str
    model_class: str
    num_parameters: Optional[int]
    max_length: int
    vocabulary_size: int
    sample_input: str
    sample_output: str


def load_pretrained_and_generate(
    model_name: str = PRETRAINED_MODEL,
    prompt: str = "Support tickets",
    max_length: int = PRETRAINED_MAX_LENGTH,
) -> PretrainedInfo:
    """Load a HuggingFace decoder model, generate, and record configuration."""
    try:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    except (ImportError, Exception):
        return _fallback_info(model_name, prompt)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    config = AutoConfig.from_pretrained(model_name)

    inputs = tokenizer(prompt, return_tensors="pt")
    output_ids = model.generate(
        **inputs,
        max_length=max_length,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id,
    )
    output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    num_params = sum(p.numel() for p in model.parameters())

    return PretrainedInfo(
        model_name=model_name,
        model_class=type(model).__name__,
        num_parameters=num_params,
        max_length=getattr(config, "max_position_embeddings", max_length),
        vocabulary_size=config.vocab_size,
        sample_input=prompt,
        sample_output=output_text,
    )


def _fallback_info(
    model_name: str,
    prompt: str,
) -> PretrainedInfo:
    """Return a fallback record when transformers is not installed."""
    return PretrainedInfo(
        model_name=model_name,
        model_class="(transformers not installed)",
        num_parameters=None,
        max_length=PRETRAINED_MAX_LENGTH,
        vocabulary_size=0,
        sample_input=prompt,
        sample_output="(transformers package required)",
    )