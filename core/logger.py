"""
Loguru-based logging configuration.

Three output sinks:
- stderr: INFO level (configurable)
- logs/app.log: INFO level (configurable)
- logs/metrics.log: Metrics-only via filter

Usage:
    from core.logger import logger

    # Regular logging
    logger.info("Processing message")
    logger.debug("Detailed info", extra={"msg_id": 123})

    # Metrics logging (goes to metrics.log)
    logger.bind(metrics=True).info("False Positive detected", score=0.65)
"""

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from loguru import logger

# Remove default handler
logger.remove()


def metrics_filter(record: Mapping[str, Any]) -> bool:
    """Filter for metrics-only log sink."""
    return bool(record["extra"].get("metrics", False))


def non_metrics_filter(record: Mapping[str, Any]) -> bool:
    """Filter to exclude metrics from general logs."""
    return not bool(record["extra"].get("metrics", False))


def setup_logging(
    log_level: str = "INFO",
    file_log_level: str = "INFO",
    logs_dir: Path = Path("logs"),
    rotation: str = "5 MB",
    retention: str = "7 days",
) -> None:
    """
    Configure logging with three sinks.

    Args:
        log_level: Minimum level for stderr output
        file_log_level: Minimum level for app.log output
        logs_dir: Directory for log files
        rotation: When to rotate log files (e.g., "10 MB", "1 day")
        retention: How long to keep old log files
    """
    # Ensure logs directory exists
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Clear existing handlers (for reinitialization)
    logger.remove()

    # Format for console (colored, concise)
    console_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{file.name}:{line}</cyan> | "
        "<level>{message}</level> | "
        "{extra}"
    )

    # Format for files (detailed, with extra data)
    file_format = (
        "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {file.name}:{line} | {message} | {extra}"
    )

    # Metrics format (structured for parsing)
    metrics_format = "{time:YYYY-MM-DD HH:mm:ss.SSS} | METRIC | {message} | {extra}"

    # 1. stderr sink - INFO level (configurable), excludes metrics
    logger.add(
        sys.stderr,
        format=console_format,
        level=log_level,
        filter=non_metrics_filter,
        colorize=True,
        backtrace=True,
        diagnose=True,
    )

    # 2. app.log sink - configurable level with rotation
    logger.add(
        logs_dir / "app.log",
        format=file_format,
        level=file_log_level,
        filter=non_metrics_filter,
        rotation=rotation,
        retention=retention,
        compression="zip",
        encoding="utf-8",
        enqueue=True,  # Thread-safe async writing
    )

    # 3. metrics.log sink - Metrics only
    logger.add(
        logs_dir / "metrics.log",
        format=metrics_format,
        level="INFO",
        filter=metrics_filter,
        rotation=rotation,
        retention=retention,
        compression="zip",
        encoding="utf-8",
        enqueue=True,
    )

    logger.info(
        "Logging configured",
        log_level=log_level,
        file_log_level=file_log_level,
        logs_dir=str(logs_dir),
        rotation=rotation,
    )


# Convenience function for metrics logging
def log_metric(
    message: str,
    metric_type: str = "general",
    **kwargs: Any,
) -> None:
    """
    Log a metric entry.

    Args:
        message: Metric description
        metric_type: Category of metric (e.g., "false_positive", "latency")
        **kwargs: Additional metric data

    Example:
        log_metric("False Positive detected", metric_type="spam_detection", score=0.65, text_hash="abc123")
    """
    logger.bind(metrics=True, metric_type=metric_type, **kwargs).info(message)


__all__ = ["logger", "setup_logging", "log_metric"]
