# Day 06 — Viva Answers

## 1. When should a missing value be imputed versus retained?

Impute only when there is a defensible assumption for the field, the method is documented, and downstream users can distinguish observed from estimated values. For example, a median may be suitable for a particular model feature after checking its distribution. If there is no justified value, retain missingness or reject the row when the field is required. In this pipeline an unrecorded resolution time or rating stays missing; neither is replaced with zero.

## 2. What is the difference between `loc` and `iloc`?

`loc` selects by index/column labels, such as `frame.loc[2, "priority"]`; label slices include the end label. `iloc` selects by integer position, such as `frame.iloc[2, 1]`; positional slices exclude the end position. In this project boolean masks select rows while `.iloc` is used to assemble valid and rejected record positions.

## 3. Why can joins create duplicate rows?

A merge returns a row for every matching key pair. If the key occurs twice on the left and three times on the right, that key produces six result rows. Check key uniqueness and specify/validate the intended relationship (`one_to_one`, `one_to_many`, etc.) before relying on merged counts.

## 4. What can go wrong when converting strings to numeric values?

Malformed strings can become errors or missing values; permissive parsing may accept formats the data contract did not intend; and numeric conversion can produce infinity, lose precision, or erase distinctions such as an integer-only rating versus a decimal. Validate syntax, range, finiteness and missingness explicitly, then retain missing values when no imputation rule is justified.
