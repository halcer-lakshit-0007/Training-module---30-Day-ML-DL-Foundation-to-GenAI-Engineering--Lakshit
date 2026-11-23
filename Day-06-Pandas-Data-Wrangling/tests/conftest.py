from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def ticket_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": "T1",
                "customer": "  alice johnson ",
                "priority": " HIGH ",
                "category": "Billing",
                "status": " OPEN ",
                "description": "  Cannot view invoice ",
                "created_at": "2024-01-15",
                "resolution_time_hours": "",
                "customer_rating": "",
            },
            {
                "id": "T2",
                "customer": "Bob Smith",
                "priority": "low",
                "category": "Technical",
                "status": "closed",
                "description": "App crashes",
                "created_at": "2024-01-16",
                "resolution_time_hours": "4.5",
                "customer_rating": "4",
            },
            {
                "id": "T3",
                "customer": "Carol White",
                "priority": "urgent",
                "category": "unlisted",
                "status": "pending",
                "description": "Cannot log in",
                "created_at": "2024-01-17",
                "resolution_time_hours": "1.5",
                "customer_rating": "3",
            },
        ]
    ).astype("string")
