from __future__ import annotations

from pathlib import Path

import pandas as pd

from ticket_wrangling.analytics import build_summaries
from ticket_wrangling.pipeline import run_pipeline


def test_day03_sample_group_summaries_match_expected_values() -> None:
    result = run_pipeline(
        Path(__file__).resolve().parents[1]
        / "data"
        / "raw"
        / "tickets.csv"
    )
    summaries = result.summaries

    priorities = summaries["priority"].set_index("priority")
    assert priorities["tickets"].to_dict() == {
        "urgent": 1, "high": 2, "medium": 2, "low": 2
    }

    statuses = summaries["status"].set_index("status")
    assert statuses["tickets"].to_dict() == {
        "open": 2, "pending": 2, "resolved": 1, "closed": 2
    }

    categories = summaries["category"].set_index("category")
    assert categories.loc["technical", "mean_resolution_hours"] == 6.25
    assert categories.loc["billing", "mean_resolution_hours"] == 3.0
    assert categories.loc["unknown", "mean_resolution_hours"] == 1.5
    assert categories.loc["general", "tickets"] == 0

    ratings = summaries["rating"].set_index("rating")["tickets"]
    assert ratings.to_dict() == {
        "1": 0, "2": 0, "3": 2, "4": 3, "5": 1, "unrated": 1
    }


def test_empty_summary_and_analytics_do_not_mutate_input() -> None:
    empty = pd.DataFrame(
        {
            "id": pd.Series(dtype="string"),
            "priority": pd.Series(dtype="string"),
            "status": pd.Series(dtype="string"),
            "category": pd.Series(dtype="string"),
            "resolution_time_hours": pd.Series(dtype="float64"),
            "customer_rating": pd.Series(dtype="Int64"),
        }
    )
    original = empty.copy(deep=True)

    summaries = build_summaries(empty)

    assert summaries["priority"]["tickets"].sum() == 0
    assert summaries["status"]["tickets"].sum() == 0
    assert summaries["category"]["tickets"].sum() == 0
    assert summaries["rating"]["tickets"].sum() == 0
    pd.testing.assert_frame_equal(empty, original)
