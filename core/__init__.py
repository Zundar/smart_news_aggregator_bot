"""Core Module - Configuration, Logging, Exceptions."""

from core.config import config
from core.exceptions import (
    AppError,
    ConfigError,
    DatabaseError,
    DuplicateMessageError,
    IngestionError,
    MLError,
    RecommendationError,
    ScoringError,
    ServiceError,
    VectorizerError,
)
from core.logger import log_metric, logger, setup_logging

__all__ = [
    # Config
    "config",
    # Logger
    "logger",
    "setup_logging",
    "log_metric",
    # Exceptions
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
