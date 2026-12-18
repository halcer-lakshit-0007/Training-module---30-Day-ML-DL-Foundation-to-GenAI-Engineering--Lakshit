"""Audit text emptiness, repeated descriptions, label conflicts, and splits."""

from typing import Dict, Tuple

import pandas as pd

from ticket_ml.data import PreparedDataset, TemporalSplit


def _description_summary(frame: pd.DataFrame, scope: str) -> Dict[str, object]:
    text = frame["description"].fillna("").astype(str).str.strip()
    nonblank = text.ne("")
    grouped = (
        pd.DataFrame({"description": text[nonblank], "category": frame.loc[nonblank, "category"]})
        .groupby("description", sort=True)
    )
    repeated = grouped.size().gt(1)
    conflicts = grouped["category"].nunique().gt(1)
    rows_in_conflicts = int(grouped.size().loc[conflicts].sum()) if conflicts.any() else 0
    return {
        "scope": scope,
        "rows": int(len(frame)),
        "blank_description_rows": int((~nonblank).sum()),
        "nonblank_description_rows": int(nonblank.sum()),
        "distinct_nonblank_descriptions": int(text.loc[nonblank].nunique()),
        "repeated_description_rows": int(
            nonblank.sum() - text.loc[nonblank].nunique()
        ),
        "repeated_description_templates": int(repeated.sum()),
        "conflicting_label_templates": int(conflicts.sum()),
        "rows_in_conflicting_label_templates": rows_in_conflicts,
    }


def build_text_audits(
    prepared: PreparedDataset,
    split: TemporalSplit,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summaries = [
        _description_summary(prepared.frame, "all_curated"),
        _description_summary(split.train, "train"),
        _description_summary(split.validation, "validation"),
        _description_summary(split.test, "test"),
    ]
    class_rows = []
    for split_name, frame in (
        ("train", split.train),
        ("validation", split.validation),
        ("test", split.test),
    ):
        for label, count in frame["category"].value_counts().items():
            class_rows.append({
                "scope": split_name,
                "category": label,
                "ticket_count": int(count),
            })

    repeated_rows = []
    text = prepared.frame["description"].fillna("").astype(str).str.strip()
    nonblank = text.ne("")
    rows = prepared.frame.loc[nonblank, ["ticket_id", "category"]].copy()
    rows["description"] = text.loc[nonblank]
    for description, group in rows.groupby("description", sort=True):
        if len(group) < 2:
            continue
        counts = group["category"].value_counts().sort_index()
        repeated_rows.append({
            "description": description,
            "row_count": int(len(group)),
            "category_counts": "; ".join(
                f"{label}={int(count)}" for label, count in counts.items()
            ),
            "distinct_categories": int(counts.size),
            "conflicting_labels": bool(counts.size > 1),
            "example_ticket_ids": ", ".join(
                group["ticket_id"].astype(str).head(5).tolist()
            ),
        })
    repeated = pd.DataFrame(
        repeated_rows,
        columns=(
            "description",
            "row_count",
            "category_counts",
            "distinct_categories",
            "conflicting_labels",
            "example_ticket_ids",
        ),
    )
    return (
        pd.DataFrame(summaries),
        pd.DataFrame(class_rows),
        repeated,
    )
