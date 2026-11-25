from __future__ import annotations

import pandas as pd
import pytest

from ticket_wrangling.errors import DataQualityError
from ticket_wrangling.processor import clean_tickets
from ticket_wrangling.schema import normalize_columns


def test_cleaning_normalizes_values_and_keeps_missing_values(ticket_frame: pd.DataFrame) -> None:
    original = ticket_frame.copy(deep=True)

    result = clean_tickets(ticket_frame)

    assert result.rejected.empty
    assert result.cleaned["customer"].tolist() == ["Alice Johnson", "Bob Smith", "Carol White"]
    assert result.cleaned["priority"].tolist() == ["high", "low", "urgent"]
    assert result.cleaned["status"].tolist() == ["open", "closed", "pending"]
    assert result.cleaned["category"].tolist() == ["billing", "technical", "unknown"]
    assert result.cleaned["created_at"].dtype == "datetime64[ns]"
    assert result.cleaned["resolution_time_hours"].dtype == "float64"
    assert str(result.cleaned["customer_rating"].dtype) == "Int64"
    assert pd.isna(result.cleaned.loc[0, "resolution_time_hours"])
    assert pd.isna(result.cleaned.loc[0, "customer_rating"])
    pd.testing.assert_frame_equal(ticket_frame, original)


@pytest.mark.parametrize(
    ("column", "value", "expected_issue"),
    [
        ("customer", "", "customer is required"),
        ("priority", "critical", "priority is not a supported value"),
        ("status", "in progress", "status is not a supported value"),
        ("created_at", "not-a-date", "created_at is not a valid ISO 8601 date"),
        ("resolution_time_hours", "-1", "resolution_time_hours must not be negative"),
        ("resolution_time_hours", "inf", "resolution_time_hours must be finite"),
        (
            "resolution_time_hours",
            "1e400",
            "resolution_time_hours is not representable as a finite number",
        ),
        (
            "resolution_time_hours",
            "9" * 1000,
            "resolution_time_hours is not representable as a finite number",
        ),
        ("resolution_time_hours", "2_0", "resolution_time_hours is not numeric"),
        ("customer_rating", "3.5", "customer_rating must be a whole number"),
        ("customer_rating", "6", "customer_rating must be between 1 and 5"),
        (
            "customer_rating",
            "9" * 1000,
            "customer_rating is not representable as a number",
        ),
    ],
)
def test_invalid_values_reject_only_the_affected_row(
    ticket_frame: pd.DataFrame, column: str, value: str, expected_issue: str
) -> None:
    ticket_frame.loc[0, column] = value

    result = clean_tickets(ticket_frame)

    assert result.cleaned["id"].tolist() == ["T2", "T3"]
    assert expected_issue in result.rejected.loc[0, "issues"]
    assert result.rejected.loc[0, "record_number"] == 1


def test_duplicate_ids_ignore_case_and_whitespace(ticket_frame: pd.DataFrame) -> None:
    duplicate = ticket_frame.iloc[[1]].copy()
    duplicate.loc[:, "id"] = " t2 "
    combined = pd.concat([ticket_frame, duplicate], ignore_index=True)

    result = clean_tickets(combined)

    assert result.cleaned["id"].tolist() == ["T1", "T2", "T3"]
    assert result.rejected.loc[0, "ticket_id"] == "t2"
    assert result.rejected.loc[0, "issues"] == "duplicate ticket id"


def test_missing_required_values_and_overlong_descriptions_are_reported(
    ticket_frame: pd.DataFrame,
) -> None:
    ticket_frame.loc[0, "id"] = " "
    ticket_frame.loc[0, "description"] = "x" * 501

    result = clean_tickets(ticket_frame)

    assert "id is required" in result.rejected.loc[0, "issues"]
    assert "description exceeds 500 characters" in result.rejected.loc[0, "issues"]


def test_schema_rejects_missing_and_ambiguous_headers() -> None:
    with pytest.raises(DataQualityError, match="Missing required column"):
        normalize_columns(["id", "priority"])
    with pytest.raises(DataQualityError, match="duplicate columns"):
        normalize_columns(["id", " ID ", "customer", "priority", "category",
                           "status", "description", "created_at"])


def test_optional_numeric_columns_can_be_absent(ticket_frame: pd.DataFrame) -> None:
    result = clean_tickets(ticket_frame.drop(columns=["resolution_time_hours", "customer_rating"]))

    assert result.rejected.empty
    assert result.cleaned["resolution_time_hours"].isna().all()
    assert result.cleaned["customer_rating"].isna().all()
