"""Prepare and chronologically split ticket-category records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


class DataQualityError(ValueError):
    """Raised when source data or partitions are unusable."""

CANONICAL_LABELS = ("Account", "Billing", "Product", "Shipping", "Technical")
FEATURE_COLUMNS = ("description", "channel", "priority")
LABEL_ALIASES = {"tech": "Technical"}
TRAIN_END = pd.Timestamp("2025-08-01")
VALIDATION_END = pd.Timestamp("2025-10-01")
REQUIRED_COLUMNS = {
    "ticket_id", "category", "created_at", "description", "channel", "priority"
}


@dataclass(frozen=True)
class PreparedDataset:
    frame: pd.DataFrame
    audit: pd.DataFrame
    raw_rows: int


@dataclass(frozen=True)
class TemporalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def prepare_dataset(source_path: Path) -> PreparedDataset:
    source_path = Path(source_path)
    if not source_path.is_file():
        raise DataQualityError(f"Input CSV does not exist or is not a file: {source_path}")
    try:
        raw = pd.read_csv(source_path, dtype="string", keep_default_na=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataQualityError(f"Unable to read the source CSV: {exc}") from exc
    missing = sorted(REQUIRED_COLUMNS.difference(raw.columns))
    if missing:
        raise DataQualityError("Input CSV is missing required columns: " + ", ".join(missing))

    raw_rows = len(raw)
    data = raw.copy()
    data["ticket_id"] = data["ticket_id"].str.strip()
    data["category_raw"] = data["category"].str.strip()
    normalized = data["category_raw"].str.casefold()
    canonical = {label.casefold(): label for label in CANONICAL_LABELS}
    data["category"] = normalized.map(canonical).astype("string")
    data["category"] = data["category"].fillna(
        normalized.map(LABEL_ALIASES).astype("string")
    )
    data["created_at"] = pd.to_datetime(
        data["created_at"].str.strip(), format="%Y-%m-%d", errors="coerce"
    )
    for column in FEATURE_COLUMNS:
        data[column] = data[column].fillna("").astype(str).str.strip()
    data["channel"] = data["channel"].str.title()
    data["priority"] = data["priority"].str.title()

    has_id = data["ticket_id"].ne("")
    duplicate_id = has_id & data["ticket_id"].duplicated(keep="first")
    missing_target = data["category_raw"].eq("")
    unknown_target = ~missing_target & data["category"].isna()
    invalid_date = data["created_at"].isna()
    keep = has_id & ~duplicate_id & data["category"].notna() & data["created_at"].notna()
    prepared = data.loc[
        keep, ["ticket_id", "created_at", "category", *FEATURE_COLUMNS]
    ].copy()
    prepared = prepared.sort_values(
        ["created_at", "ticket_id"], kind="mergesort"
    ).reset_index(drop=True)

    if prepared.empty:
        raise DataQualityError("No rows remain after target, ID, and date validation.")
    if set(prepared["category"].unique()) != set(CANONICAL_LABELS):
        raise DataQualityError("The curated dataset must contain all five target classes.")

    audit = pd.DataFrame([
        {"check": "raw_rows", "value": raw_rows},
        {"check": "blank_ticket_id_rows", "value": int((~has_id).sum())},
        {"check": "duplicate_ticket_id_rows_removed", "value": int(duplicate_id.sum())},
        {"check": "missing_target_rows", "value": int(missing_target.sum())},
        {"check": "unrecognized_target_rows", "value": int(unknown_target.sum())},
        {"check": "tech_alias_rows_normalized", "value": int(normalized.isin(LABEL_ALIASES).sum())},
        {"check": "invalid_created_at_rows", "value": int(invalid_date.sum())},
        {"check": "retained_rows", "value": len(prepared)},
    ])
    audit = pd.concat([
        audit,
        pd.DataFrame(
            [{"check": f"class_count_{label.casefold()}",
              "value": int(prepared["category"].eq(label).sum())}
             for label in CANONICAL_LABELS]
        ),
    ], ignore_index=True)
    return PreparedDataset(prepared, audit, raw_rows)


def split_chronologically(frame: pd.DataFrame) -> TemporalSplit:
    train = frame.loc[frame["created_at"] < TRAIN_END].copy()
    validation = frame.loc[
        (frame["created_at"] >= TRAIN_END) & (frame["created_at"] < VALIDATION_END)
    ].copy()
    test = frame.loc[frame["created_at"] >= VALIDATION_END].copy()
    splits = {"train": train, "validation": validation, "test": test}
    for name, subset in splits.items():
        if subset.empty:
            raise DataQualityError(f"The chronological {name} split is empty.")
        if subset["ticket_id"].duplicated().any():
            raise DataQualityError(
                f"The chronological {name} split contains duplicate ticket IDs."
            )
        if set(subset["category"].unique()) != set(CANONICAL_LABELS):
            raise DataQualityError(
                f"The chronological {name} split does not contain all five classes."
            )
    id_sets = [set(subset["ticket_id"]) for subset in splits.values()]
    if id_sets[0] & id_sets[1] or id_sets[0] & id_sets[2] or id_sets[1] & id_sets[2]:
        raise DataQualityError("A ticket ID occurs in more than one chronological split.")
    return TemporalSplit(train=train, validation=validation, test=test)
