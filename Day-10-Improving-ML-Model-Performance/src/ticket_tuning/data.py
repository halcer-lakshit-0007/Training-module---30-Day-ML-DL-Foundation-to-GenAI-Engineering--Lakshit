"""Load, curate, and chronologically split ticket records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

CANONICAL_LABELS = ("Account", "Billing", "Product", "Shipping", "Technical")
FEATURE_COLUMNS = ("description", "channel", "priority")
LABEL_ALIASES = {"tech": "Technical"}
TRAIN_END = pd.Timestamp("2025-08-01")
VALIDATION_END = pd.Timestamp("2025-10-01")
REQUIRED_COLUMNS = {
    "ticket_id", "category", "created_at", "description", "channel", "priority"
}


class DataQualityError(ValueError):
    """Raised when source data or a required time partition is unusable."""


@dataclass(frozen=True)
class TemporalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def load_and_split(source_path: Path) -> TemporalSplit:
    source_path = Path(source_path)
    if not source_path.is_file():
        raise DataQualityError(f"Input CSV does not exist or is not a file: {source_path}")
    try:
        raw = pd.read_csv(source_path, dtype="string", keep_default_na=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataQualityError(f"Unable to read the source CSV: {exc}") from exc

    missing_columns = sorted(REQUIRED_COLUMNS.difference(raw.columns))
    if missing_columns:
        raise DataQualityError(
            "Input CSV is missing required columns: " + ", ".join(missing_columns)
        )

    data = raw.copy()
    data["ticket_id"] = data["ticket_id"].str.strip()
    raw_labels = data["category"].str.strip()
    normalized_labels = raw_labels.str.casefold()
    canonical = {label.casefold(): label for label in CANONICAL_LABELS}
    data["category"] = normalized_labels.map(canonical).astype("string")
    data["category"] = data["category"].fillna(
        normalized_labels.map(LABEL_ALIASES).astype("string")
    )
    data["created_at"] = pd.to_datetime(
        data["created_at"].str.strip(), format="%Y-%m-%d", errors="coerce"
    )
    for column in FEATURE_COLUMNS:
        data[column] = data[column].fillna("").astype(str).str.strip()
    data["channel"] = data["channel"].str.title()
    data["priority"] = data["priority"].str.title()

    valid_id = data["ticket_id"].ne("")
    duplicate_id = valid_id & data["ticket_id"].duplicated(keep="first")
    valid = (
        valid_id
        & ~duplicate_id
        & data["category"].notna()
        & data["created_at"].notna()
    )
    frame = data.loc[
        valid, ["ticket_id", "created_at", "category", *FEATURE_COLUMNS]
    ].sort_values(["created_at", "ticket_id"], kind="mergesort").reset_index(drop=True)
    if frame.empty:
        raise DataQualityError("No rows remain after target, ID, and date validation.")
    if frame["ticket_id"].duplicated().any():
        raise DataQualityError("Duplicate ticket IDs remain after curation.")

    train = frame.loc[frame["created_at"] < TRAIN_END].copy()
    validation = frame.loc[
        (frame["created_at"] >= TRAIN_END)
        & (frame["created_at"] < VALIDATION_END)
    ].copy()
    test = frame.loc[frame["created_at"] >= VALIDATION_END].copy()
    splits = {"train": train, "validation": validation, "test": test}
    for name, subset in splits.items():
        if subset.empty:
            raise DataQualityError(f"The chronological {name} split is empty.")
        if name != "test" and set(subset["category"].unique()) != set(CANONICAL_LABELS):
            raise DataQualityError(
                f"The chronological {name} split does not contain all five classes."
            )
    ids = [set(subset["ticket_id"]) for subset in splits.values()]
    if any(ids[left] & ids[right] for left in range(3) for right in range(left + 1, 3)):
        raise DataQualityError("A ticket ID occurs in more than one chronological split.")
    return TemporalSplit(train, validation, test)
