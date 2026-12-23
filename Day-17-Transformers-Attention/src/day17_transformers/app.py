"""FastAPI add-on: Pydantic request bodies and response models."""

from fastapi import FastAPI
from pydantic import BaseModel, Field


TICKET_PRIORITIES = {"Low", "Medium", "High", "Critical"}


class TicketIn(BaseModel):
    title: str = Field(..., min_length=1, max_length=200, description="Ticket title")
    description: str = Field(..., min_length=1, description="Non-empty description")
    priority: str = Field(default="Medium", description="Priority level")


class TicketOut(BaseModel):
    id: int
    title: str
    description: str
    priority: str
    validated: bool = True


_ticket_counter = 0


def create_app() -> FastAPI:
    app = FastAPI(
        title="Day 17 Ticket API",
        description="Pydantic request bodies and response models.",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/tickets", response_model=TicketOut)
    def create_ticket(ticket: TicketIn) -> TicketOut:
        global _ticket_counter
        _ticket_counter += 1

        priority = ticket.priority if ticket.priority in TICKET_PRIORITIES else "Invalid"

        return TicketOut(
            id=_ticket_counter,
            title=ticket.title,
            description=ticket.description,
            priority=priority,
        )

    return app


app = create_app()