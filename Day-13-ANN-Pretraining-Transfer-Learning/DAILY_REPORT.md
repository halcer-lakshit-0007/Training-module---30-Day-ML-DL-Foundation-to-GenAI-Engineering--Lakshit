# Daily Report — Day 13

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 13 — ANN Project, Pretraining & Transfer Learning |
| **Status** | Controlled local transfer exercise implemented |

## Topics learned

- Pretraining learns parameters for a source objective; fine-tuning updates
  transferred parameters on a target objective.
- Feature extraction freezes the transferred representation and fits a new
  target output layer.
- Inference produces predictions without learning or updating parameters.
- Transfer can fail when source features are not relevant to the target, and
  license/provenance checks are part of model governance.

## What I can explain without notes

When frozen features are practical, what fine-tuning changes, how domain shift
can limit source representations, why weights and data have separate
provenance, and what a fair scratch comparison needs. See
[`docs/day13_viva_answers.md`](docs/day13_viva_answers.md).

## Implementation completed

- Audited the Day 11 pipeline and retained its stratified split,
  train-only scaling, validation checkpointing, error analysis, and pinned
  dependencies in the linked report.
- Built an offline source-task pretraining and target-task experiment using
  bundled scikit-learn digits.
- Compared source hidden-layer feature extraction, fine-tuning, and a scratch
  baseline on identical low-label target samples.
- Recorded disjoint data partitions, source-model provenance, curves,
  per-seed metrics, test predictions, and limitations.

## Tests and experiment results

Warnings-as-errors test results are saved in `logs/test_results.txt`; actual
CLI output is in `logs/experiment_output.txt`. Detailed evidence is in
`reports/`. The Day 11, Day 12, and Day 13 test suites passed together:
**28 tests passed** with warnings treated as errors.

| Strategy | Validation BCE mean ± SD | Test accuracy mean ± SD | Test recall for digit 8 mean ± SD |
|---|---:|---:|---:|
| Scratch | 0.0062 ± 0.0008 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Frozen features | 0.2893 ± 0.1461 | 0.9545 ± 0.0197 | 0.9380 ± 0.0484 |
| Fine-tuning | 0.0105 ± 0.0060 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

Both scratch and fine-tuning achieved 100% accuracy on this fixed test set
for all three seeds; fine-tuning did not improve accuracy over scratch.
Frozen-feature transfer was lower (mean accuracy 0.9545 ± 0.0197) and had
mean test BCE 0.1948 ± 0.0592. This suggests the parity-pretrained frozen
representation was less suitable for 0-vs-8 than either model trained or
adapted end-to-end, but the tiny target-label and test sets do not establish
general performance.

## One bug or challenge and root cause

Feature extraction requires the hidden layer to remain bit-for-bit unchanged
while the new target head learns. The shared ANN trainer originally always
updated both layers; it now has an explicit `train_hidden_layer` setting, with
a regression test confirming the frozen parameters do not change while output
parameters do.

## One design decision and why

No third-party pretrained checkpoint was downloaded. The project creates a
small source-task ANN from documented, disjoint rows, making its model and
data provenance inspectable without GPU access, network downloads, or an
unverified external license.

## Blocker and what I tried

The brief permits a guided minimal example when suitable external models or
compute are not available. The included scikit-learn digits data and
existing NumPy ANN make an offline, reproducible transfer demonstration
possible. It does not claim cross-domain or production transfer.

The results show why transfer is not guaranteed to help: the frozen
odd/even representation underperformed the scratch baseline here, while
fine-tuning tied the scratch model's test accuracy. The 88-row target test set
and three seeds are a limited demonstration, not broad evidence.

## Tomorrow's plan

Continue the 30-day curriculum with the next assigned module.
