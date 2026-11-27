from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def synthetic_tickets() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "Day-01-Python-Engineering-Ticket-Data-Pipeline"
        / "data"
        / "tickets_synthetic.csv"
    )
