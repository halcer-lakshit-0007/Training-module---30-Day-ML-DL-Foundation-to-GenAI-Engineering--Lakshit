# Day 12 — Training Deep Learning Models

## Dataset and controlled protocol

The Day 11 ANN and its train-only StandardScaler are reused on the same
stratified 60/20/20 split of 569 bundled breast-cancer examples. The network
remains 30 → 16 → 1; batch size (32), seed-controlled initialization,
maximum epochs (250), early-stopping patience (25), min_delta (1e-5), and
validation-loss checkpoint selection are held constant. Momentum is 0.9; Adam
uses beta1=0.9, beta2=0.999, and epsilon=1e-8. Three seeds
(42, 43, 44) are run per setting. Experiments use training and validation
only; after configuration selection by lowest mean validation binary
cross-entropy, the seed 42 model for that configuration is scored
once on test.

## Hypotheses declared before running

| Experiment | Changed factor | Optimizer | Learning rate | Hypothesis |
|---|---|---|---:|---|
| sgd_reference_lr_0_03 | reference | sgd | 0.030 | The Day 11 baseline provides the control for all comparisons. |
| momentum_sgd_lr_0_03 | optimizer | momentum | 0.030 | Momentum may accelerate progress along consistent gradient directions. |
| adam_lr_0_03 | optimizer | adam | 0.030 | Adaptive per-parameter steps may improve convergence, but this learning rate may be too aggressive for Adam. |
| sgd_lower_lr_0_01 | learning rate | sgd | 0.010 | A lower rate may make updates steadier but may underfit within the epoch budget. |
| sgd_higher_lr_0_1 | learning rate | sgd | 0.100 | A higher rate may reach a good region faster or overshoot and destabilize validation loss. |

Optimizer comparisons hold learning rate at 0.03; learning-rate comparisons
hold plain SGD fixed. Each non-reference setting changes one factor. The
higher learning rate is intentionally a sensitivity check, not a recommended
production value.

## Repeated validation results

| Experiment | Optimizer | LR | Validation BCE mean ± SD | Accuracy mean ± SD | Malignant recall mean ± SD | ROC-AUC mean ± SD | Best epoch mean | Runtime mean (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sgd_reference_lr_0_03 | sgd | 0.030 | 0.0848 ± 0.0082 | 0.9766 ± 0.0051 | 0.9767 ± 0.0000 | 0.9947 ± 0.0004 | 175.0 | 0.166 |
| momentum_sgd_lr_0_03 | momentum | 0.030 | 0.0846 ± 0.0122 | 0.9766 ± 0.0051 | 0.9767 ± 0.0000 | 0.9949 ± 0.0013 | 21.0 | 0.021 |
| adam_lr_0_03 | adam | 0.030 | 0.0761 ± 0.0063 | 0.9708 ± 0.0051 | 0.9690 ± 0.0134 | 0.9955 ± 0.0008 | 8.0 | 0.023 |
| sgd_lower_lr_0_01 | sgd | 0.010 | 0.0941 ± 0.0089 | 0.9708 ± 0.0134 | 0.9690 ± 0.0134 | 0.9934 ± 0.0014 | 250.0 | 0.104 |
| sgd_higher_lr_0_1 | sgd | 0.100 | 0.0833 ± 0.0087 | 0.9766 ± 0.0051 | 0.9767 ± 0.0000 | 0.9950 ± 0.0009 | 65.3 | 0.064 |

All per-seed metrics and per-epoch training/validation curves are saved in
`trial_metrics.csv` and `learning_curves.csv`. The experiment summary includes
standard deviations across the three seeds. Runtime is measured wall-clock
time and is informational; machine load affects it.

## Selection and final test estimate

Selected by mean validation binary cross-entropy: **`adam_lr_0_03`**
(adam, learning rate
0.030). The selected configuration reduced mean validation loss by 0.0087 relative to the SGD reference.

This selection criterion trades off thresholded metrics: the selected
Adam setting's mean validation accuracy was
0.9708 versus
0.9766 for the SGD reference, and its
mean malignant recall was 0.9690
versus 0.9767. Its mean ROC-AUC
was 0.9955 versus
0.9947. Therefore, lower validation BCE
does not mean every decision metric improved. If false negatives carry higher
cost, that objective and an appropriate threshold must be specified using
validation data before training; this experiment did not tune a threshold.

The one-time final test run uses the selected configuration's seed
42 model. Test accuracy was **0.9825**, malignant
recall **0.9524**, malignant F1
**0.9756**, ROC-AUC **0.9967**, and binary
cross-entropy **0.0633**. It made
2 false-negative and 0
false-positive errors. This single test estimate was not used for selection
and is not averaged over seeds.

## Follow-up on errors in the Day 11 report

The [Day 11 report](../../Day-11-Deep-Learning-Fundamentals-ANN/reports/run_summary.md)
recorded two validation mistakes: row 40 was a false negative (malignant
probability 0.052), and row 363 was a false positive (probability 0.823).
The table checks those same dataset rows using the selected Day 12 model at
seed 42; this post-selection validation review did not affect the experiment
choice or change the 0.5 threshold.

| Dataset row | Actual | Day 11 prediction (malignant probability) | Day 12 prediction (malignant probability) | Day 12 review |
|---:|---|---|---|---|
| 40 | malignant | benign (0.052) | benign (0.058) | still misclassified |
| 363 | benign | malignant (0.823) | malignant (0.816) | still misclassified |

`previous_error_review.csv` preserves these row-level results. The Day 11
report's test metrics imply three false negatives and no false positives;
Day 12's test confusion counts are shown above. Both days used the same fixed
test split, so this is a retrospective comparison, not an independent
untouched test-set confirmation. It does not change validation-only model
selection.

## Curve interpretation and uncertainty

| Experiment | Train BCE at best → stop (mean) | Validation BCE at best → stop (mean) | Early-stopped runs |
|---|---:|---:|---:|
| sgd_reference_lr_0_03 | 0.0414 → 0.0381 | 0.0848 → 0.0855 | 2/3 |
| momentum_sgd_lr_0_03 | 0.0373 → 0.0173 | 0.0846 → 0.0943 | 3/3 |
| adam_lr_0_03 | 0.0364 → 0.0028 | 0.0761 → 0.1098 | 3/3 |
| sgd_lower_lr_0_01 | 0.0604 → 0.0604 | 0.0941 → 0.0941 | 0/3 |
| sgd_higher_lr_0_1 | 0.0383 → 0.0281 | 0.0833 → 0.0870 | 3/3 |

The selected configuration's mean validation-minus-training BCE gap was
0.0397. For the selected configuration, mean training BCE fell by 0.0337 while validation BCE rose by 0.0337 between the best checkpoint and the patience stop. That is an overfitting tendency late in training; restoring the best checkpoint avoids using the later weights. The selected
Adam pattern occurs
in 3/3 runs.
Early stopping restores the best validation checkpoint, but does not prove
generalization beyond this fixed split.

The lower-rate SGD setting reached the 250-epoch limit in all three runs and
had the highest mean validation BCE (0.0941), consistent with slower
optimization under this epoch budget; it is not proof that the architecture
underfits. Both losses remaining high would be consistent with underfitting or
inadequate optimization. If overfitting persists in future runs, test weight
decay or dropout as a separate controlled change; if both losses stay high,
consider more optimization or model capacity. Image-style augmentation is not
appropriate for this tabular dataset. No regularizer or augmentation was
introduced in this optimizer-focused matrix, so those effects remain
untested.

One run is insufficient to claim a stable optimizer advantage: initialization
and mini-batch order vary with seed. Three runs provide a basic variability
estimate, not a definitive statistical comparison.

## Reproducibility and limitations

Python `3.9.6`, NumPy `1.26.4`, SciPy
`1.13.1`, and scikit-learn `1.5.2` are recorded
with pinned dependencies. The split seed is 42; training seeds are 42, 43, and
44. The optimizer implementation and defaults are in the sibling Day 11
package. The small public dataset is for learning only and is not evidence of
clinical performance or real-world generalization.
