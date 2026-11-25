"""Repeatable CSV-to-clean-data and analytics pipeline."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Union

import pandas as pd

from ticket_wrangling.analytics import build_summaries
from ticket_wrangling.errors import DataQualityError
from ticket_wrangling.processor import CleaningResult, clean_tickets
from ticket_wrangling.schema import OPTIONAL_COLUMNS, normalize_columns

PathLike = Union[str, Path]


@dataclass(frozen=True)
class PipelineResult:
    """All deterministic outputs from one input file."""

    source_path: Path
    raw: pd.DataFrame
    cleaned: pd.DataFrame
    rejected: pd.DataFrame
    quality: pd.DataFrame
    summaries: Dict[str, pd.DataFrame]


def _validate_csv_structure(path: Path) -> list[str]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle, strict=True)
            header = next(reader, None)
            if header is None:
                raise DataQualityError("The input CSV is empty.")
            normalized = normalize_columns(header)
            for record_number, row in enumerate(reader, start=1):
                if not any(value.strip() for value in row):
                    continue
                if len(row) > len(header):
                    raise DataQualityError(
                        f"CSV record {record_number} has {len(row)} fields; "
                        f"the header defines {len(header)}."
                    )
            return normalized
    except UnicodeDecodeError as exc:
        raise DataQualityError("The input file is not valid UTF-8 text.") from exc
    except csv.Error as exc:
        raise DataQualityError(f"The input CSV is malformed: {exc}.") from exc
    except OSError as exc:
        raise DataQualityError(f"Cannot read input file '{path}': {exc}.") from exc


def read_raw_csv(path: PathLike) -> pd.DataFrame:
    """Read a CSV without interpreting blank cells as imputed values."""
    input_path = Path(path)
    normalized_columns = _validate_csv_structure(input_path)
    try:
        frame = pd.read_csv(
            input_path,
            dtype="string",
            keep_default_na=False,
            na_filter=False,
            encoding="utf-8-sig",
            on_bad_lines="error",
        )
    except pd.errors.EmptyDataError as exc:
        raise DataQualityError("The input CSV is empty.") from exc
    except pd.errors.ParserError as exc:
        raise DataQualityError(f"The input CSV could not be parsed: {exc}.") from exc
    except UnicodeDecodeError as exc:
        raise DataQualityError("The input file is not valid UTF-8 text.") from exc
    except OSError as exc:
        raise DataQualityError(f"Cannot read input file '{input_path}': {exc}.") from exc

    frame.columns = normalized_columns
    for column in frame.columns:
        frame[column] = frame[column].fillna("").astype("string")
    return frame


def quality_summary(raw: pd.DataFrame, result: CleaningResult) -> pd.DataFrame:
    """Describe row counts, source nulls, retained nulls and key integrity."""
    rows: list[tuple[str, Union[int, float, bool]]] = [
        ("rows_read", len(raw)),
        ("valid_rows", len(result.cleaned)),
        ("rejected_rows", len(result.rejected)),
        (
            "rejection_rate_percent",
            round((len(result.rejected) / len(raw) * 100) if len(raw) else 0.0, 2),
        ),
        ("unique_clean_ticket_ids", int(result.cleaned["id"].nunique())),
        (
            "duplicate_ticket_ids",
            int(
                result.rejected["issues"]
                .astype("string")
                .str.contains("duplicate ticket id", na=False)
                .sum()
            ),
        ),
    ]
    for column in ("id", "customer", "priority", "category", "status", "description",
                   "created_at", *OPTIONAL_COLUMNS):
        if column in raw:
            missing = raw[column].isna() | raw[column].astype("string").str.strip().eq("")
        else:
            missing = pd.Series(True, index=raw.index)
        rows.append((f"raw_missing_{column}", int(missing.sum())))
    rows.extend(
        [
            (
                "cleaned_missing_resolution_time_hours",
                int(result.cleaned["resolution_time_hours"].isna().sum()),
            ),
            (
                "cleaned_missing_customer_rating",
                int(result.cleaned["customer_rating"].isna().sum()),
            ),
            (
                "cleaned_unknown_category",
                int(result.cleaned["category"].eq("unknown").sum()),
            ),
        ]
    )
    return pd.DataFrame(
        {
            "metric": [metric for metric, _ in rows],
            "value": pd.Series([value for _, value in rows], dtype="object"),
        }
    )


def run_pipeline(path: PathLike) -> PipelineResult:
    """Read, validate, clean and summarize one CSV without altering its source."""
    raw = read_raw_csv(path)
    cleaning = clean_tickets(raw)
    return PipelineResult(
        source_path=Path(path).resolve(),
        raw=raw,
        cleaned=cleaning.cleaned,
        rejected=cleaning.rejected,
        quality=quality_summary(raw, cleaning),
        summaries=build_summaries(cleaning.cleaned),
    )
