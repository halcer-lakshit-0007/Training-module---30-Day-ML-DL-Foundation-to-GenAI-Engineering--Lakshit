# ANN Project, Pretraining & Transfer Learning — Day 13

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 13 — ANN Project, Pretraining & Transfer Learning |
| **Exercise** | Pretrain on digit parity; compare frozen features, fine-tuning, and scratch on a low-label digit task |
| **Positive target** | Digit 8 (digit 0 is negative) |

## What this exercise demonstrates

The project creates its own small source-task ANN on the even/odd digit
classification problem, then transfers its hidden layer to the separate
digit-8-vs-digit-0 task. It compares:

1. **From scratch:** train a randomly initialized full ANN on 40 target labels.
2. **Feature extraction:** copy the source hidden layer, freeze its weights,
   replace the source output layer with a new randomly initialized target
   output, and train only that output.
3. **Fine-tuning:** copy the same source hidden layer and train the full model
   on the target labels.

The example is intentionally local and self-contained. No external
pretrained checkpoint, network access, GPU, or additional ML framework is
required. The source ANN is trained in this project; it is not represented as
a third-party pretrained model.

## Setup

Run from this directory. The editable Day 11 dependency reuses the tested
NumPy ANN implementation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run and test

```bash
python -m day13_transfer
python -m pytest -q -W error
```

Outputs are written to `reports/`. To use another output directory:

```bash
python -m day13_transfer --output-dir path/to/reports
```

## Experiment controls

- Dataset: the bundled `sklearn.datasets.load_digits` 8×8 handwritten digits,
  represented by 64 pixel values scaled to `[0, 1]`.
- Data split: a fixed stratified holdout; source pretraining, source
  validation, target training, target validation, and target test rows are
  disjoint by original dataset row.
- Target label budget: 20 examples of each target class for training and 10
  of each for validation. All strategies use these same examples.
- Network: 64 → 16 → 1, same initialization seeds, SGD learning rate, batch
  size for the target stage, epoch limit, patience, and validation checkpoint
  rule.
- Repeats: seeds 42, 43, and 44. Reported standard deviations describe
  initialization/training variability on the fixed partitions, not population
  uncertainty.
- Evaluation: validation BCE restores each candidate's best checkpoint.
  Every predeclared candidate is then evaluated on the same held-out target
  test rows. The test set is not used to tune epochs or choose a model.

`data_split_manifest.csv` provides an auditable row-level split; `learning_curves.csv`
contains source pretraining and target training curves; `trial_metrics.csv`,
`experiment_summary.csv`, and `test_predictions.csv` retain per-seed and
per-example results.

## Reading the results carefully

Pretraining is supervised learning on a source objective before target-task
training. Fine-tuning allows transferred parameters to change; feature
extraction freezes the transferred representation and trains a new task head.
Inference only performs a forward prediction and does not update weights.

The source and target share the same small image domain but use different
label tasks, so this is not a cross-domain transfer study. Parity features may
or may not help distinguish 0 from 8. Transfer is not assumed to be better:
compare the three strategies on the same target data, inspect seed variation
and errors, and make no gain claim unsupported by the saved results. A small,
fixed test set and three seeds are not enough to establish production
performance.

## Provenance, licensing, and limitations

The digit data is provided by the pinned scikit-learn package as
`sklearn.datasets.load_digits`; the package version and row-level partition
are recorded by the run. The source model is generated locally by the
documented code, using the source rows and seeds listed in
`source_pretraining_metrics.csv`. No external model weights are downloaded or
redistributed. Do not infer the upstream dataset's license from
scikit-learn's own package license; check the upstream data terms before
redistribution or commercial use. This is a learning example, not a
production model.

See [the Day 13 technical viva](docs/day13_viva_answers.md) and
[the generated experiment report](reports/run_report.md).
