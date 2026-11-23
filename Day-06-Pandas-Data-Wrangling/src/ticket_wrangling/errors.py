"""Expected input and schema errors for the Pandas pipeline."""


class DataQualityError(ValueError):
    """Input data cannot be processed under the declared ticket schema."""
