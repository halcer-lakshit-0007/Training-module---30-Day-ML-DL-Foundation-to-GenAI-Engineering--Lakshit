from __future__ import annotations

import pandas as pd

from ticket_eda.profile import build_profile


def test_profile_reports_schema_missingness_and_unique_counts(ticket_frame: pd.DataFrame) -> None:
    original = ticket_frame.copy(deep=True)

    profile = build_profile(ticket_frame)

    columns = profile.column_profile.set_index("column")
    assert columns.loc["customer_rating", "dtype"] == "Int64"
    assert columns.loc["customer_rating", "missing"] == 1
    assert columns.loc["category", "unique_values"] == 3
    assert columns.loc["id", "unique_values"] == 5
    assert profile.missingness.set_index("column").loc[
        "customer_rating", "missing_percent"
    ] == 20.0
    pd.testing.assert_frame_equal(ticket_frame, original)


def test_numeric_summary_reports_descriptive_stats_and_iqr_outliers(
    ticket_frame: pd.DataFrame,
) -> None:
    profile = build_profile(ticket_frame)
    stats = profile.numeric_summary.set_index("column")

    assert stats.loc["resolution_time_hours", "count"] == 5
    assert stats.loc["resolution_time_hours", "mean"] == 12.0
    assert stats.loc["resolution_time_hours", "median"] == 3.0
    assert stats.loc["resolution_time_hours", "iqr_outliers"] == 1
    assert stats.loc["customer_rating", "count"] == 4
    assert stats.loc["customer_rating", "mean"] == 2.75


def test_frequency_tables_keep_zero_categories_and_unrated_rows(
    ticket_frame: pd.DataFrame,
) -> None:
    profile = build_profile(ticket_frame)
    categories = profile.categorical_counts.query("field == 'category'").set_index("value")
    ratings = profile.rating_distribution.set_index("rating")["tickets"]

    assert categories.loc["billing", "tickets"] == 2
    assert categories.loc["general", "tickets"] == 0
    assert categories.loc["billing", "share_percent"] == 40.0
    assert ratings.to_dict() == {
        "1": 1, "2": 1, "3": 1, "4": 0, "5": 1, "unrated": 1
    }


def test_empty_frame_yields_valid_empty_profile(ticket_frame: pd.DataFrame) -> None:
    profile = build_profile(ticket_frame.iloc[0:0].copy())

    assert profile.column_profile.empty is False
    assert profile.numeric_summary["count"].sum() == 0
    assert profile.categorical_counts["tickets"].sum() == 0
    assert profile.rating_distribution["tickets"].sum() == 0
