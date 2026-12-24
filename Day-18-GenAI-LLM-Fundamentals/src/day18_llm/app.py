"""FastAPI add-on: status codes, HTTPException, and custom error handlers.

Reuses SchemaError from Day 3's ticket_pipeline.errors to demonstrate
mapping domain exceptions to clean HTTP responses.
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from .errors import SchemaError


TICKET_PRIORITIES = {"Low", "Medium", "High", "Critical"}
_tickets_db: dict[int, dict] = {}
_ticket_counter = 0


def create_app() -> FastAPI:
    app = FastAPI(
        title="Day 18 Ticket API",
        description="Status codes, HTTPException, and custom error handlers.",
    )

    # --- Custom exception handler for SchemaError ---
    @app.exception_handler(SchemaError)
    def schema_error_handler(request, exc: SchemaError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"error": str(exc), "code": "SCHEMA_ERROR"},
        )

    @app.exception_handler(RequestValidationError)
    def validation_handler(request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error": "Validation failed", "detail": exc.errors()},
        )

    # --- Generic fallback ---
    @app.exception_handler(Exception)
    def generic_handler(request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "code": "INTERNAL_ERROR"},
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/tickets", status_code=201)
    def create_ticket(
        title: str = "",
        description: str = "",
        priority: str = "Medium",
    ) -> dict:
        global _ticket_counter
        _ticket_counter += 1

        if not title or not description:
            raise SchemaError("Title and description must be non-empty")

        if priority not in TICKET_PRIORITIES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid priority '{priority}'. Must be one of {sorted(TICKET_PRIORITIES)}",
            )

        ticket = {"id": _ticket_counter, "title": title, "description": description, "priority": priority}
        _tickets_db[_ticket_counter] = ticket
        return ticket

    @app.get("/tickets/{ticket_id}")
    def get_ticket(ticket_id: int) -> dict:
        if ticket_id not in _tickets_db:
            raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
        return _tickets_db[ticket_id]

    return app


app = create_app()