"""Ticket input schema and categorical conventions."""

from __future__ import annotations

from collections.abc import Iterable

from ticket_wrangling.errors import DataQualityError

REQUIRED_COLUMNS: tuple[str, ...] = (
    "id",
    "customer",
    "priority",
    "category",
    "status",
    "description",
    "created_at",
)
OPTIONAL_COLUMNS: tuple[str, ...] = ("resolution_time_hours", "customer_rating")

PRIORITY_ORDER: tuple[str, ...] = ("urgent", "high", "medium", "low")
STATUS_ORDER: tuple[str, ...] = ("open", "pending", "resolved", "closed")
CATEGORY_ORDER: tuple[str, ...] = (
    "billing",
    "technical",
    "account",
    "general",
    "unknown",
)


def normalize_columns(columns: Iterable[object]) -> list[str]:
    """Normalize header names and reject ambiguous or incomplete schemas."""
    normalized = [str(column).strip().lower() for column in columns]
    if any(not column for column in normalized):
        raise DataQualityError("The CSV header contains a blank column name.")
    if len(set(normalized)) != len(normalized):
        raise DataQualityError(
            "The CSV header contains duplicate columns after trimming and lower-casing."
        )

    missing = sorted(set(REQUIRED_COLUMNS).difference(normalized))
    if missing:
        raise DataQualityError(
            f"Missing required column(s): {', '.join(missing)}."
        )
    return normalized
