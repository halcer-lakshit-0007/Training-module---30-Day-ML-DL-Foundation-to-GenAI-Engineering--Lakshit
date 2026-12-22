"""FastAPI add-on for path and query parameters."""

from typing import Optional

from fastapi import FastAPI


TICKET_PRIORITIES = {"Low", "Medium", "High", "Critical"}


def create_app() -> FastAPI:
    app = FastAPI(
        title="Day 16 Ticket API",
        description="Path parameters and query validation with FastAPI.",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/tickets/{ticket_id}")
    def get_ticket(ticket_id: int) -> dict[str, int]:
        return {"ticket_id": ticket_id}

    @app.get("/tickets")
    def list_tickets(priority: Optional[str] = None, limit: int = 10) -> dict[str, object]:
        if priority is not None and priority not in TICKET_PRIORITIES:
            priority = "Invalid"
        return {"priority": priority, "limit": limit}

    return app


app = create_app()
