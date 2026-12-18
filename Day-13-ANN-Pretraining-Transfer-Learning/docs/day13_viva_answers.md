# Day 13 technical viva

## 1. When is feature extraction preferable to fine-tuning?

Feature extraction is useful when target labels or compute are scarce and the
source representation is already relevant. Freezing the representation
reduces the number of trainable parameters and limits how much a small target
set can alter the learned features. Fine-tuning may help when there are enough
target examples and resources to adapt the representation, but it can
overfit or catastrophically change useful source features.

## 2. What is domain shift?

Domain shift means the target input distribution differs from the source
distribution. Related changes can also occur in label balance or in the
relationship between inputs and labels. A representation learned on the
source may not work well for the target; source validation performance alone
cannot establish target performance. Day 13 changes the label task while
keeping the same digit-image domain, so it does not measure cross-domain
shift.

## 3. Why check pretrained model licenses?

Model weights, code, and training data can have different owners and terms.
Use, modification, redistribution, attribution, and commercial use may be
restricted differently. Record the exact model/version and source, check its
license and data provenance, and do not assume an OSS library license also
covers weights or training data. Day 13 downloads no external checkpoint;
the model is trained locally.

## 4. What evidence is needed before claiming transfer learning improved results?

Use the same held-out target data, same target-label budget, same evaluation
metrics, and a prespecified scratch baseline. Keep preprocessing and
evaluation consistent, report repeated runs and variability, inspect errors,
and ensure test data did not affect selection or tuning. Ideally validate the
result on more than one representative split or dataset. A favorable
single-seed score on a small test partition is not sufficient evidence.

## Key terms

- **Pretraining:** optimize model parameters for a source task or objective
  before using them on a target task.
- **Fine-tuning:** continue training some or all pretrained parameters on
  target data.
- **Feature extraction:** freeze a pretrained representation and train a new
  task head.
- **Inference:** use the trained model to produce predictions without
  updating parameters.
