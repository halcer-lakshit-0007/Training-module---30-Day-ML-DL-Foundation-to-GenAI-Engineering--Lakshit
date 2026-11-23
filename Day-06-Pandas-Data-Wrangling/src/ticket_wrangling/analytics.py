"""Pure Pandas summaries over cleaned ticket frames."""

from __future__ import annotations

import pandas as pd

from ticket_wrangling.schema import CATEGORY_ORDER, PRIORITY_ORDER, STATUS_ORDER


def _group_summary(frame: pd.DataFrame, column: str, order: tuple[str, ...]) -> pd.DataFrame:
    grouped = frame.groupby(column, observed=True).agg(
        tickets=("id", "size"),
        mean_resolution_hours=("resolution_time_hours", "mean"),
        rated_tickets=("customer_rating", "count"),
        mean_rating=("customer_rating", "mean"),
    )
    result = grouped.reindex(order)
    result["tickets"] = result["tickets"].fillna(0).astype("int64")
    result["rated_tickets"] = result["rated_tickets"].fillna(0).astype("int64")
    result[["mean_resolution_hours", "mean_rating"]] = result[
        ["mean_resolution_hours", "mean_rating"]
    ].round(2)
    return result.rename_axis(column).reset_index()


def priority_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Counts and observed resolution/rating means in fixed priority order."""
    return _group_summary(frame, "priority", PRIORITY_ORDER)


def status_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Counts and observed resolution/rating means in fixed status order."""
    return _group_summary(frame, "status", STATUS_ORDER)


def category_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Counts and observed resolution/rating means in the ticket category order."""
    return _group_summary(frame, "category", CATEGORY_ORDER)


def rating_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the distribution of ratings, including an explicit unrated row."""
    counts = frame["customer_rating"].value_counts(dropna=True)
    labels = [str(rating) for rating in range(1, 6)] + ["unrated"]
    values = [int(counts.get(rating, 0)) for rating in range(1, 6)]
    values.append(int(frame["customer_rating"].isna().sum()))
    return pd.DataFrame({"rating": labels, "tickets": values})


def build_summaries(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build every required summary without changing ``frame``."""
    return {
        "priority": priority_summary(frame),
        "status": status_summary(frame),
        "category": category_summary(frame),
        "rating": rating_summary(frame),
    }
