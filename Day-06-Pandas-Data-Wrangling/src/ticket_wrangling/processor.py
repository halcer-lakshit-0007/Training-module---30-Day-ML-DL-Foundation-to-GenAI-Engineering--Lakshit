"""Schema validation and explicit row-level cleaning rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from ticket_wrangling.errors import DataQualityError
from ticket_wrangling.schema import OPTIONAL_COLUMNS, normalize_columns

MAX_DESCRIPTION_LENGTH = 500
_REQUIRED_VALUES = ("id", "customer", "priority", "status", "description", "created_at")
_PRIORITIES = frozenset({"low", "medium", "high", "urgent"})
_STATUSES = frozenset({"open", "pending", "resolved", "closed"})
_CATEGORIES = frozenset({"billing", "technical", "account", "general", "unknown"})
_NUMBER_TEXT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_INTEGER_TEXT = r"[+-]?\d+"


@dataclass(frozen=True)
class CleaningResult:
    """Clean tickets and privacy-conscious row rejection details."""

    cleaned: pd.DataFrame
    rejected: pd.DataFrame


def clean_tickets(raw: pd.DataFrame) -> CleaningResult:
    """Return normalized valid rows and reasons for rejected rows.

    The input frame is never mutated. Optional hours and ratings remain missing
    when absent; invalid values reject only their row instead of being imputed.
    """
    normalized_columns = normalize_columns(raw.columns)
    work = raw.copy(deep=True)
    work.columns = normalized_columns

    for column in work.columns:
        work[column] = work[column].astype("string").fillna("").str.strip()
    for column in OPTIONAL_COLUMNS:
        if column not in work:
            work[column] = pd.Series("", index=work.index, dtype="string")

    count = len(work)
    issues: list[list[str]] = [[] for _ in range(count)]

    def add_issue(mask: pd.Series, message: str) -> None:
        for position in np.flatnonzero(mask.to_numpy(dtype=bool)):
            issues[int(position)].append(message)

    for column in _REQUIRED_VALUES:
        add_issue(work[column].eq(""), f"{column} is required")
    add_issue(
        work["description"].str.len().gt(MAX_DESCRIPTION_LENGTH),
        f"description exceeds {MAX_DESCRIPTION_LENGTH} characters",
    )

    identifiers = work["id"].str.casefold()
    seen: set[str] = set()
    duplicate_mask = pd.Series(False, index=work.index)
    for position, identifier in enumerate(identifiers):
        if identifier:
            if identifier in seen:
                duplicate_mask.iloc[position] = True
            else:
                seen.add(identifier)
    add_issue(duplicate_mask, "duplicate ticket id")

    work["priority"] = work["priority"].str.casefold()
    bad_priority = work["priority"].ne("") & ~work["priority"].isin(_PRIORITIES)
    add_issue(bad_priority, "priority is not a supported value")

    work["status"] = work["status"].str.casefold()
    bad_status = work["status"].ne("") & ~work["status"].isin(_STATUSES)
    add_issue(bad_status, "status is not a supported value")

    work["category"] = work["category"].str.casefold()
    work.loc[~work["category"].isin(_CATEGORIES), "category"] = "unknown"
    work["customer"] = work["customer"].str.title()

    dates = pd.to_datetime(work["created_at"], format="ISO8601", errors="coerce")
    invalid_date = work["created_at"].ne("") & dates.isna()
    add_issue(invalid_date, "created_at is not a valid ISO 8601 date")
    work["created_at"] = dates

    hours_text = work["resolution_time_hours"]
    valid_hours_text = hours_text.str.fullmatch(_NUMBER_TEXT).fillna(False)
    hours = pd.to_numeric(hours_text.mask(hours_text.eq("")), errors="coerce")
    add_issue(
        hours_text.ne("") & ~valid_hours_text,
        "resolution_time_hours is not numeric",
    )
    add_issue(
        hours_text.ne("") & valid_hours_text & hours.isna(),
        "resolution_time_hours is not representable as a finite number",
    )
    finite_hours = pd.Series(
        np.isfinite(hours.fillna(0).to_numpy(dtype="float64")),
        index=work.index,
    )
    add_issue(hours.notna() & ~finite_hours, "resolution_time_hours must be finite")
    add_issue(hours.notna() & hours.lt(0), "resolution_time_hours must not be negative")
    work["resolution_time_hours"] = hours.astype("float64")

    rating_text = work["customer_rating"]
    valid_integer_text = rating_text.str.fullmatch(_INTEGER_TEXT).fillna(False)
    numeric_ratings = pd.to_numeric(
        rating_text.where(valid_integer_text), errors="coerce"
    )
    add_issue(
        rating_text.ne("") & ~valid_integer_text,
        "customer_rating must be a whole number",
    )
    add_issue(
        rating_text.ne("") & valid_integer_text & numeric_ratings.isna(),
        "customer_rating is not representable as a number",
    )
    add_issue(
        numeric_ratings.notna()
        & ~numeric_ratings.between(1, 5, inclusive="both"),
        "customer_rating must be between 1 and 5",
    )
    work["customer_rating"] = numeric_ratings.astype("Int64")

    rejected_positions = [position for position, row_issues in enumerate(issues) if row_issues]
    valid_positions = [position for position, row_issues in enumerate(issues) if not row_issues]

    cleaned = work.iloc[valid_positions].copy()
    rejected = pd.DataFrame(
        {
            "record_number": [position + 1 for position in rejected_positions],
            "ticket_id": [
                str(work["id"].iloc[position]) for position in rejected_positions
            ],
            "issues": [
                "; ".join(issues[position]) for position in rejected_positions
            ],
        },
        columns=["record_number", "ticket_id", "issues"],
    )
    return CleaningResult(cleaned=cleaned.reset_index(drop=True), rejected=rejected)
