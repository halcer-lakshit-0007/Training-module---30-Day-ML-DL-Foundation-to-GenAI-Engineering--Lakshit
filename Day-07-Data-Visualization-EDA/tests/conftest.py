from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def ticket_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["T1", "T2", "T3", "T4", "T5"],
            "customer": ["A", "B", "C", "D", "E"],
            "priority": ["high", "low", "medium", "urgent", "low"],
            "category": ["billing", "technical", "billing", "technical", "unknown"],
            "status": ["closed", "resolved", "pending", "closed", "open"],
            "description": ["a", "b", "c", "d", "e"],
            "created_at": pd.date_range("2024-01-01", periods=5),
            "resolution_time_hours": [1.0, 2.0, 3.0, 4.0, 50.0],
            "customer_rating": pd.Series([1, 2, 3, pd.NA, 5], dtype="Int64"),
        }
    )
