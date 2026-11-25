"""Tabular profiling of the cleaned ticket dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from ticket_wrangling.schema import CATEGORY_ORDER, PRIORITY_ORDER, STATUS_ORDER

NUMERIC_COLUMNS: tuple[str, ...] = ("resolution_time_hours", "customer_rating")
COUNT_ORDERS = {
    "category": CATEGORY_ORDER,
    "priority": PRIORITY_ORDER,
    "status": STATUS_ORDER,
}


@dataclass(frozen=True)
class DataProfile:
    """Schema, missingness, numeric statistics and category frequency tables."""

    column_profile: pd.DataFrame
    missingness: pd.DataFrame
    numeric_summary: pd.DataFrame
    categorical_counts: pd.DataFrame
    rating_distribution: pd.DataFrame


def build_profile(frame: pd.DataFrame) -> DataProfile:
    """Profile all columns without modifying the supplied DataFrame."""
    row_count = len(frame)
    column_rows: list[dict[str, object]] = []
    missing_rows: list[dict[str, object]] = []
    for column in frame.columns:
        missing = int(frame[column].isna().sum())
        column_rows.append(
            {
                "column": column,
                "dtype": str(frame[column].dtype),
                "non_null": row_count - missing,
                "missing": missing,
                "missing_percent": round(missing / row_count * 100, 2) if row_count else 0.0,
                "unique_values": int(frame[column].nunique(dropna=True)),
            }
        )
        missing_rows.append(
            {
                "column": column,
                "missing": missing,
                "missing_percent": round(missing / row_count * 100, 2) if row_count else 0.0,
            }
        )

    numeric_rows: list[dict[str, object]] = []
    for column in NUMERIC_COLUMNS:
        values = pd.to_numeric(frame[column], errors="coerce").dropna().astype("float64")
        if values.empty:
            numeric_rows.append(
                {
                    "column": column,
                    "count": 0,
                    "mean": None,
                    "median": None,
                    "std": None,
                    "min": None,
                    "q1": None,
                    "q3": None,
                    "max": None,
                    "iqr_outliers": 0,
                }
            )
            continue
        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        iqr = q3 - q1
        outliers = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
        numeric_rows.append(
            {
                "column": column,
                "count": int(values.count()),
                "mean": round(float(values.mean()), 2),
                "median": round(float(values.median()), 2),
                "std": round(float(values.std()), 2) if len(values) > 1 else None,
                "min": float(values.min()),
                "q1": q1,
                "q3": q3,
                "max": float(values.max()),
                "iqr_outliers": outliers,
            }
        )

    categorical_rows: list[dict[str, object]] = []
    for column, order in COUNT_ORDERS.items():
        counts = frame[column].value_counts(dropna=False)
        for value in order:
            count = int(counts.get(value, 0))
            categorical_rows.append(
                {
                    "field": column,
                    "value": value,
                    "tickets": count,
                    "share_percent": round(count / row_count * 100, 2) if row_count else 0.0,
                }
            )

    rating_counts = frame["customer_rating"].value_counts(dropna=True)
    rating_rows = [
        {"rating": str(rating), "tickets": int(rating_counts.get(rating, 0))}
        for rating in range(1, 6)
    ]
    rating_rows.append(
        {"rating": "unrated", "tickets": int(frame["customer_rating"].isna().sum())}
    )

    return DataProfile(
        column_profile=pd.DataFrame(
            column_rows,
            columns=[
                "column", "dtype", "non_null", "missing", "missing_percent", "unique_values"
            ],
        ),
        missingness=pd.DataFrame(
            missing_rows, columns=["column", "missing", "missing_percent"]
        ),
        numeric_summary=pd.DataFrame(
            numeric_rows,
            columns=[
                "column", "count", "mean", "median", "std", "min", "q1", "q3", "max",
                "iqr_outliers",
            ],
        ),
        categorical_counts=pd.DataFrame(
            categorical_rows, columns=["field", "value", "tickets", "share_percent"]
        ),
        rating_distribution=pd.DataFrame(rating_rows, columns=["rating", "tickets"]),
    )


def numeric_stat(profile: DataProfile, column: str, stat: str) -> Optional[float]:
    """Return one numeric profile value, or None when no observations exist."""
    match = profile.numeric_summary.loc[
        profile.numeric_summary["column"].eq(column), stat
    ]
    if match.empty or pd.isna(match.iloc[0]):
        return None
    return float(match.iloc[0])
