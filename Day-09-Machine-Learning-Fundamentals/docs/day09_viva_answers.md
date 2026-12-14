# Day 09 Viva Answers

## 1. Precision vs recall in ticket routing

Precision answers whether tickets predicted for a team actually belong there.
Recall answers whether the model finds all tickets belonging to that team.
For example, high Billing precision means routed Billing tickets are usually
Billing tickets; high recall means fewer real Billing tickets are missed.

## 2. What cross-validation estimates

Cross-validation estimates how model performance may vary across resamples of
training data. It provides a validation estimate and helps compare choices;
it does not replace a separately held final test set.

## 3. Why compare against a naive baseline

A naïve baseline shows whether the trained model contributes value beyond a
simple rule. It prevents an apparently high score from hiding a weak or
trivial classifier.

## 4. What confusion matrices reveal that accuracy cannot

A confusion matrix shows exactly which true classes are confused with other
classes. Accuracy can hide systematic false positives or false negatives,
especially when classes are imbalanced.
