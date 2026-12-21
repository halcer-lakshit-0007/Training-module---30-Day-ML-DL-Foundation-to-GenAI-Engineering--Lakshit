"""FastAPI add-on: a minimal health endpoint."""

from fastapi import FastAPI


def create_app() -> FastAPI:
    app = FastAPI(
        title="Day 15 RNN Health API",
        description="A tiny FastAPI and ASGI health-check exercise.",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
