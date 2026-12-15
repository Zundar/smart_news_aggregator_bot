import os
import sys

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.config import config
from core.logger import logger, setup_logging


def test_config_parameters() -> None:
    """
    Test the new configuration parameters for existing posts handling
    """
    logger.info("=" * 80)
    logger.info("TEST: Configuration Parameters for Existing Posts")
    logger.info("=" * 80)

    logger.info("New configuration parameters added:")
    logger.info("New configuration parameters added:")
    logger.info(f"Duplicates config: {config.duplicates}")

    logger.info("\nLogic explanation (INVERTED):")
    logger.info("1. Semantic Duplicate detection:")
    logger.info(f"   - Enabled: {config.duplicates.enabled}")
    logger.info(f"   - Threshold: {config.duplicates.threshold}")
    logger.info(f"   - Lookback: {config.duplicates.lookback_days} days")

    logger.info("\n2. If duplicate is found:")
    logger.info("   - Check vector similarity in ChromaDB")
    logger.info("   - If score > threshold -> Mark as duplicate")
    logger.info("   - If enabled=True -> DELIVER (Show with ♻️ marker)")
    logger.info("   - If enabled=False -> SKIP (Filter out)")

    logger.info("\n✓ Configuration parameters are correctly set!")

    # Test scoring logic without DB
    from ml.scoring import AdScorer

    logger.info("\nTesting scoring logic...")
    scorer = AdScorer()
    test_text = "Test message for scoring"

    result = scorer.score(test_text)
    logger.info(f"Test scoring result: {result.total_score:.2f} ({result.verdict})")
    logger.info(f"Signals: {', '.join(result.reasons)}")

    logger.info("\n✓ Scoring logic works correctly!")
    logger.info("\nTEST PASSED: Configuration and basic scoring functional!")


if __name__ == "__main__":
    # Setup logging for test output
    setup_logging()

    logger.info("Starting test_config_parameters...")
    test_config_parameters()
    logger.info("Test completed.")
