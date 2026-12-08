"""Domain exceptions. The API layer maps them to HTTP status codes."""


class IoTAnomalyError(Exception):
    """Base class for all project errors."""


class DataValidationError(IoTAnomalyError):
    """Input data does not match the expected schema or format."""


class InvalidImageError(DataValidationError):
    """An uploaded file could not be decoded as an image."""


class ModelNotFoundError(IoTAnomalyError):
    """A model artifact is missing or has not been trained/loaded."""


class ModelNotFittedError(IoTAnomalyError):
    """A detector was used before ``fit`` or ``load``."""
