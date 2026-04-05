"""Domain exceptions for IntelliChat."""


class IntentClassifierNotLoadedError(RuntimeError):
    """Raised when inference is requested before a model artifact is loaded."""


class SessionNotFoundError(KeyError):
    """Raised when a session_id does not exist in the context store."""


class DatasetValidationError(ValueError):
    """Raised when the intent dataset fails schema or integrity checks."""


class ArtifactLoadError(IOError):
    """Raised when a model artifact file is missing or corrupt."""
