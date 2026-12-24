"""Minimal error hierarchy for the Day 18 API.

SchemaError is re-created here so Day 18 is self-contained and not coupled
to Day 3's package structure.
"""


class SchemaError(Exception):
    """Raised when a request schema is invalid."""
    pass