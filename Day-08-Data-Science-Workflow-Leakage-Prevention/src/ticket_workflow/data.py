"""Load, audit, and chronologically split ticket records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import pandas as pd
from ticket_wrangling.errors import DataQualityError

CANONICAL_LABELS = ("Account", "Billing", "Product", "Shipping", "Technical")
FEATURE_COLUMNS = ("description", "channel", "priority")
LABEL_ALIASES = {"tech": "Technical"}
TRAIN_END = pd.Timestamp("2025-08-01")
VALIDATION_END = pd.Timestamp("2025-10-01")
REQUIRED_COLUMNS = {
    "ticket_id",
    "category",
    "created_at",
    "description",
    "channel",
    "priority",
}


@dataclass(frozen=True)
class PreparedDataset:
    """Curated rows and the audit evidence used to create them."""

    frame: pd.DataFrame
    audit: pd.DataFrame
    raw_rows: int


@dataclass(frozen=True)
class TemporalSplit:
    """Chronologically ordered train, validation, and test records."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def _count_metric(name: str, value: object) -> dict[str, object]:
    return {"check": name, "value": value}


def prepare_dataset(source_path: Path) -> PreparedDataset:
    """Read the CSV, normalize labels, remove duplicate IDs, and audit exclusions."""
    raw = pd.read_csv(source_path, dtype="string", keep_default_na=False)
    missing_columns = sorted(REQUIRED_COLUMNS.difference(raw.columns))
    if missing_columns:
        raise DataQualityError(
            "Input CSV is missing required columns: " + ", ".join(missing_columns)
        )

    raw_rows = len(raw)
    data = raw.copy()
    data["ticket_id"] = data["ticket_id"].str.strip()
    data["category_raw"] = data["category"].str.strip()
    normalized_labels = data["category_raw"].str.casefold()
    canonical_by_key = {label.casefold(): label for label in CANONICAL_LABELS}
    data["category"] = normalized_labels.map(canonical_by_key)
    data["category"] = data["category"].fillna(normalized_labels.map(LABEL_ALIASES))
    data["created_at"] = pd.to_datetime(
        data["created_at"].str.strip(),
        format="%Y-%m-%d",
        errors="coerce",
    )
    for column in FEATURE_COLUMNS:
        data[column] = data[column].fillna("").astype(str).str.strip()
    for column in ("channel", "priority"):
        data[column] = data[column].str.title()

    has_ticket_id = data["ticket_id"].ne("")
    duplicate_id = has_ticket_id & data["ticket_id"].duplicated(keep="first")
    missing_target = data["category_raw"].eq("")
    unknown_target = ~missing_target & data["category"].isna()
    invalid_created_at = data["created_at"].isna()
    exact_duplicate_rows = int(raw.duplicated().sum())
    alias_rows = normalized_labels.isin(LABEL_ALIASES)

    keep = (
        has_ticket_id
        & ~duplicate_id
        & data["category"].notna()
        & data["created_at"].notna()
    )
    prepared = data.loc[
        keep,
        ["ticket_id", "created_at", "category", *FEATURE_COLUMNS],
    ].copy()
    prepared = prepared.sort_values(
        ["created_at", "ticket_id"], kind="mergesort"
    ).reset_index(drop=True)

    audit_rows: list[dict[str, object]] = [
        _count_metric("raw_rows", raw_rows),
        _count_metric("blank_ticket_id_rows", int((~has_ticket_id).sum())),
        _count_metric("duplicate_ticket_id_rows_removed", int(duplicate_id.sum())),
        _count_metric("missing_target_rows", int(missing_target.sum())),
        _count_metric("unrecognized_target_rows", int(unknown_target.sum())),
        _count_metric("tech_alias_rows_normalized", int(alias_rows.sum())),
        _count_metric("invalid_created_at_rows", int(invalid_created_at.sum())),
        _count_metric("exact_duplicate_rows", exact_duplicate_rows),
        _count_metric("retained_rows", len(prepared)),
        _count_metric(
            "unique_description_count",
            int(prepared["description"].nunique()),
        ),
        _count_metric(
            "repeated_description_rows",
            int(prepared["description"].duplicated(keep=False).sum()),
        ),
        _count_metric(
            "retained_start_date",
            prepared["created_at"].min().date(),
        ),
        _count_metric(
            "retained_end_date",
            prepared["created_at"].max().date(),
        ),
    ]
    audit_rows.extend(
        _count_metric(
            f"class_count_{label.casefold()}",
            int(prepared["category"].eq(label).sum()),
        )
        for label in CANONICAL_LABELS
    )
    audit = pd.DataFrame(audit_rows)

    if prepared.empty:
        raise DataQualityError("No rows remain after target, ID, and date validation.")
    if set(prepared["category"].unique()) != set(CANONICAL_LABELS):
        raise DataQualityError("The curated dataset must contain all five target classes.")
    if prepared["ticket_id"].duplicated().any():
        raise DataQualityError("Duplicate ticket IDs remain after data preparation.")

    return PreparedDataset(frame=prepared, audit=audit, raw_rows=raw_rows)


def split_chronologically(frame: pd.DataFrame) -> TemporalSplit:
    """Split by fixed calendar cutoffs to simulate future ticket predictions."""
    train = frame.loc[frame["created_at"] < TRAIN_END].copy()
    validation = frame.loc[
        (frame["created_at"] >= TRAIN_END)
        & (frame["created_at"] < VALIDATION_END)
    ].copy()
    test = frame.loc[frame["created_at"] >= VALIDATION_END].copy()
    splits: Dict[str, pd.DataFrame] = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    for name, subset in splits.items():
        if subset.empty:
            raise DataQualityError(f"The chronological {name} split is empty.")
        if set(subset["category"].unique()) != set(CANONICAL_LABELS):
            raise DataQualityError(
                f"The chronological {name} split does not contain all five classes."
            )

    id_sets = [set(subset["ticket_id"]) for subset in splits.values()]
    if any(
        id_sets[left] & id_sets[right]
        for left in range(3)
        for right in range(left + 1, 3)
    ):
        raise DataQualityError("A ticket ID occurs in more than one chronological split.")

    return TemporalSplit(train=train, validation=validation, test=test)
