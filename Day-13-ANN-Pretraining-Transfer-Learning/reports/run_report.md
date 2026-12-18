# Day 13 — ANN Project, Pretraining & Transfer Learning

## End-to-end ANN review

Day 11's [ANN experiment report](../../Day-11-Deep-Learning-Fundamentals-ANN/reports/run_summary.md)
uses a stratified 60/20/20 breast-cancer split, fits `StandardScaler` on
training rows only, trains a 30 → 16 → 1 NumPy ANN with SGD and validation
early stopping, restores the lowest-validation-loss checkpoint, and reports
threshold metrics, ROC-AUC, BCE, and reviewed validation errors. The two
reported validation mistakes were row 40 (false negative) and row 363 (false
positive). Day 11's test score was 0.9737 accuracy, 0.9286 malignant recall,
and 0.9907 ROC-AUC; its confusion counts imply three false negatives and no
false positives. Day 12 rechecked the two validation rows and found both still
misclassified by its selected model. Day 12 also added repeated optimizer/lr
runs and retained those caveats.
This project uses a separate dataset/task for its transfer demonstration.

## Pretraining, transfer and inference

**Pretraining** here means fitting a source-task ANN on
`odd_vs_even` digit classification; its learned hidden representation
is then reused for the target task. **Feature extraction** copies that hidden
layer, freezes its weights and biases, replaces the source output layer, and
fits a new target output layer. **Fine-tuning** starts from the same copied
hidden layer but allows its weights to update on target labels.
**Inference** is only a forward pass on an already trained model; it does not
update model parameters.

| Target strategy | Method | Pretrained hidden layer | Hidden layer trainable |
|---|---|---|---|
| scratch | Random initialization; train the full ANN on target labels. | no | yes |
| frozen_features | Copy the even/odd hidden layer, freeze it, and train a new target output layer. | yes | no |
| fine_tuning | Copy the even/odd hidden layer and update it with target labels. | yes | yes |

## Data, partitioning and fairness

The target task is `digit_8_vs_digit_0` (digit 8 is positive), with only
20 zero and 20 eight training labels, and 10 zero
and 10 eight validation labels. The held-out target test set has
45 zeros and 43 eights (88 total). Inputs are the
same 64 pixel features divided by 16 for all stages. Source pretraining,
target training, target validation, and target test rows are disjoint by
dataset index; the complete partition map is saved in
`data_split_manifest.csv`. Source pretraining uses only the source partition;
it never consumes target-validation or test rows.

All three target strategies receive the exact same 40 labeled target examples,
the same 20 validation examples, architecture (64 → 16 → 1), optimizer,
learning rate (0.03), batch size (8), epoch limit
(160), patience (20), min_delta (1e-05), and seeds
(42, 43, 44). The source stage uses the same optimizer
and epoch/stopping limits with batch size 32. The frozen and
fine-tuned approaches differ only in whether the copied hidden layer updates.
Each checkpoint is selected by target validation BCE; the fixed target test
set is evaluated after training for each predeclared strategy and seed. Means
and sample standard deviations summarize the three initializations.

## Results

The source odd/even model achieved mean source-validation accuracy
**0.9769** and BCE **0.0839** across seeds. This
measures source-task learning, not transfer success.

| Strategy | Validation BCE mean ± SD | Validation accuracy mean ± SD | Validation recall (8) mean ± SD | Test BCE mean ± SD | Test accuracy mean ± SD | Test recall (8) mean ± SD | Best epoch mean | Runtime mean (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| scratch | 0.0062 ± 0.0008 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0167 ± 0.0047 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 160.0 | 0.050 |
| frozen_features | 0.2893 ± 0.1461 | 0.9333 ± 0.0764 | 0.8667 ± 0.1528 | 0.1948 ± 0.0592 | 0.9545 ± 0.0197 | 0.9380 ± 0.0484 | 139.3 | 0.052 |
| fine_tuning | 0.0105 ± 0.0060 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0135 ± 0.0022 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 160.0 | 0.048 |

### Test-set error counts

Each listed strategy and seed was evaluated on the same 88 test
rows; denominators repeat the same test examples across seeds, not new
independent cases.

| Strategy | Misclassified rows per seed (seed: count, row IDs) | Unique error rows across seeds |
|---|---|---:|
| scratch | 42: 0 (none); 43: 0 (none); 44: 0 (none) | none |
| frozen_features | 42: 6 (638, 639, 1794, 554, 1002, 148); 43: 3 (482, 1794, 695); 44: 3 (1573, 1707, 1323) | 148, 482, 554, 638, 639, 695, 1002, 1323, 1573, 1707, 1794 |
| fine_tuning | 42: 0 (none); 43: 0 (none); 44: 0 (none) | none |

### Paired comparison against scratch

These are descriptive paired differences on the fixed test set for each
matching seed; zero accuracy difference means a tie, not evidence that
transfer improved the model.

| Strategy | Test accuracy delta vs scratch (mean ± SD) | Test BCE delta vs scratch (mean ± SD) | Seeds with accuracy >= scratch |
|---|---:|---:|---:|
| scratch | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | 3/3 |
| frozen_features | -0.0455 ± 0.0197 | +0.1780 ± 0.0627 | 0/3 |
| fine_tuning | +0.0000 ± 0.0000 | -0.0032 ± 0.0034 | 3/3 |

- **frozen_features:** paired mean test accuracy difference -0.0455 (SD 0.0197) and test BCE difference +0.1780 (SD 0.0627) versus scratch; accuracy was no lower in 0/3 matched seeds.
- **fine_tuning:** paired mean test accuracy difference +0.0000 (SD 0.0000) and test BCE difference -0.0032 (SD 0.0034) versus scratch; accuracy was no lower in 3/3 matched seeds.

`trial_metrics.csv`, `learning_curves.csv`, and `test_predictions.csv` retain
the per-seed evidence and row-level predictions. A transfer benefit is not claimed unless it is consistent with the
predeclared comparison and its variability. Small test size and repeated
seeds do not establish reliable population-level gains.

## Provenance, license and limitations

- **Dataset:** `sklearn.datasets.load_digits`, included in the pinned
  scikit-learn package; 1,797 labeled 8×8 grayscale digit examples. Labels
  and fixed partitions are recorded in `data_split_manifest.csv`.
- **Pretrained model:** no external checkpoint or pretrained weights were
  downloaded. The source ANN is trained in this project on the recorded
  `source_train` rows for `odd_vs_even`; its task, seeds,
  configuration, and validation scores are in
  `source_pretraining_metrics.csv`.
- **Code/dependencies:** local NumPy ANN from Day 11, NumPy
  `1.26.4`, SciPy `1.13.1`, scikit-learn
  `1.5.2`, Python `3.9.6`. Package
  versions are pinned; exact upstream dataset terms are not inferred from
  the scikit-learn package license.
- **Usage constraint:** this is a learning-only demonstration. Check the
  upstream dataset terms before redistributing the data or using it in a
  commercial setting. No model weights are distributed.
- **Domain shift:** source and target are different label tasks on the same
  small image domain, so this does not evaluate cross-domain transfer. The
  parity objective may learn features that are not useful for distinguishing
  0 from 8. This is intentionally a controlled minimal example, not evidence
  for clinical or production use.

## Conclusion and next steps

On this fixed split, scratch and fine-tuning both had mean test accuracy 1.0000 and 1.0000; fine-tuning's mean test BCE was 0.0135 versus 0.0167 for scratch. Frozen-feature transfer had mean test accuracy 0.9545 and mean test BCE 0.1948. Thus these runs show no test-accuracy gain from transfer over scratch, while the frozen representation performed worse on this target. The test set is small and easy for these classes, so this is not evidence about broader transfer-learning performance.

Feature extraction is preferable when target labels or compute are scarce
and the source representation is relevant. Fine-tuning is an option when
some target labels and compute exist to adapt to a related target task. Domain
shift is a change in the input distribution, label semantics, or both; it can
make source features less useful. Before making a transfer claim, repeat with
adequate data, prespecify the metric, compare against a same-data scratch
baseline, inspect uncertainty and errors, and preserve a genuinely untouched
test set.
