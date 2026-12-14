# Day 10 Viva Answers

## 1. How do you recognize overfitting?

Training performance is substantially better than validation performance, which
suggests the fitted model does not generalize well. Compare both on the same
metric and data task; a gap is a warning signal rather than proof by itself.

## 2. Why should the test set not be used repeatedly for tuning?

Repeated choices based on test results indirectly adapt the model to that test
set. Its score then becomes optimistic and no longer provides an independent
estimate of generalization. Use validation data for selection and reserve test
data for a final evaluation.

## 3. What changes when class weights are applied?

The training loss penalizes errors in classes according to the supplied
weights, so errors on upweighted classes matter more during fitting. Recall for
those classes may improve, but precision or performance on other classes may
decline. Weights do not change the evaluation metric or create new observations.

## 4. Can a model with lower accuracy still be better?

Yes. If classes or error costs differ, a model with lower accuracy may achieve
better macro-F1 or recall on a rare, high-cost class. Select and explain the
metric based on the task, while reporting relevant trade-offs.
