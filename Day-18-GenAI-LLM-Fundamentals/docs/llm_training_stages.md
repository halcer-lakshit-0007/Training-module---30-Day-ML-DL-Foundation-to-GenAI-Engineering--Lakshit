# LLM Training Stages

## 1. Pretraining

- **Objective**: Learn general language patterns from a large, diverse corpus.
- **Data**: Billions of tokens from books, web pages, code, etc.
- **Loss**: Next-token prediction (autoregressive).
- **Output**: A base model that can generate fluent text but has not been
  aligned to any specific task or instruction format.

## 2. Instruction Tuning (Supervised Fine-Tuning)

- **Objective**: Teach the model to follow instructions and respond in a
  helpful format.
- **Data**: Instruction-response pairs (human-written or synthetic).
- **Loss**: Next-token prediction on the response portion.
- **Output**: A model that responds to prompts conversationally.

## 3. Preference Tuning (RLHF / DPO)

- **Objective**: Align the model's outputs with human preferences (helpful,
  harmless, honest).
- **Data**: Human preference rankings of multiple model outputs.
- **Method**: Reinforcement learning (RLHF) or direct preference optimisation
  (DPO).
- **Output**: A model that is more helpful, less harmful, and better at
  refusing inappropriate requests.

## 4. Domain Fine-Tuning (Optional)

- **Objective**: Adapt the model to a specific domain or task (e.g., legal,
  medical, code).
- **Data**: Domain-specific text or task examples.
- **Output**: A specialised model that performs well on in-domain tasks but
  may lose general capability (catastrophic forgetting).

## Key distinction

| Stage | Data source | Goal | Cost |
|---|---|---|---|
| Pretraining | Raw internet corpus | General language ability | Very high (millions of $) |
| Instruction tuning | Curated pairs | Instruction following | Moderate |
| Preference tuning | Human rankings | Safety and helpfulness | Moderate |
| Domain fine-tuning | Domain text | Specialisation | Low |