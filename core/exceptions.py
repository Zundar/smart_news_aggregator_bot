"""
Custom exceptions for the application.

Hierarchy:
    AppError (base)
    ├── ConfigError
    ├── DatabaseError
    │   └── DuplicateMessageError
    ├── MLError
    │   ├── VectorizerError
    │   └── ScoringError
    └── ServiceError
        ├── IngestionError
        └── RecommendationError
"""


class AppError(Exception):
    """Base exception for all application errors."""

    def __init__(self, message: str, details: dict[str, object] | None = None):
        self.message = message
        self.details = details or {}
        super().__init__(self.message)

    def __str__(self) -> str:
        if self.details:
            return f"{self.message} | Details: {self.details}"
        return self.message


# --- Configuration Errors ---


class ConfigError(AppError):
    """Configuration-related errors."""

    pass


# --- Database Errors ---


class DatabaseError(AppError):
    """Database operation errors."""

    pass


class DuplicateMessageError(DatabaseError):
    """Raised when attempting to insert a duplicate message."""

    def __init__(self, content_hash: str):
        super().__init__(
            message="Duplicate message detected",
            details={"content_hash": content_hash},
        )
        self.content_hash = content_hash


# --- ML Errors ---


class MLError(AppError):
    """Machine learning related errors."""

    pass


class VectorizerError(MLError):
    """Text vectorization errors."""

    pass


class ScoringError(MLError):
    """Scoring calculation errors."""

    pass


# --- Service Errors ---


class ServiceError(AppError):
    """Business logic service errors."""

    pass


class IngestionError(ServiceError):
    """Message ingestion errors."""

    pass


class RecommendationError(ServiceError):
    """Recommendation system errors."""

    pass


__all__ = [
    "AppError",
    "ConfigError",
    "DatabaseError",
    "DuplicateMessageError",
    "MLError",
    "VectorizerError",
    "ScoringError",
    "ServiceError",
    "IngestionError",
    "RecommendationError",
]
