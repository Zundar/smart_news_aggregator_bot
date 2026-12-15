import asyncio
import os
import sys
from unittest.mock import MagicMock

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.config import config
from core.logger import logger, setup_logging

# Mocking external services
sys.modules["ml.vector_store"] = MagicMock()
sys.modules["ml.vectorizer"] = MagicMock()
sys.modules["database.session"] = MagicMock()


async def test_semantic_duplicate_logic() -> None:
    """
    Test the semantic duplicate detection logic with mocks.
    """
    logger.info("=" * 80)
    logger.info("TEST: Semantic Duplicate Detection")
    logger.info("=" * 80)

    # 1. Test Config
    logger.info("\n1. Checking Configuration:")
    logger.info(f"Duplicates config: {config.duplicates}")

    assert isinstance(config.duplicates.enabled, bool)
    assert isinstance(config.duplicates.threshold, float)
    assert isinstance(config.duplicates.lookback_days, int)
    logger.info("✓ Config structure is correct")

    # 2. Mock IngestionService components
    from services.ingestion import IngestionService

    # Mock vector_store
    mock_vs = sys.modules["ml.vector_store"].vector_store

    # Scenario A: No duplicates found
    logger.info("\n2. Testing Scenario: Unique Post")
    mock_vs.search.return_value = {"ids": [[]], "distances": [[]]}

    service = IngestionService()

    # Mock check_semantic_duplicate to use the mocked VS
    # We need to patch the method or just call it if we can rely on import
    # Since we mocked sys.modules, IngestionService should use the mock_vs

    is_dup, dup_id, score = await service.check_semantic_duplicate("test", [0.1, 0.2])
    logger.info(f"Result: is_dup={is_dup}, score={score}")

    if not is_dup:
        logger.info("✓ Correctly identified unique post")
    else:
        logger.error("❌ Failed: Found duplicate where none exists")

    # Scenario B: Duplicate found (High similarity)
    logger.info("\n3. Testing Scenario: Semantic Duplicate")

    # Setup mock to return a close match
    # ChromaDB returns distance. For cosine: distance = 1 - similarity
    # If threshold is 0.90, we need similarity > 0.90, so distance < 0.10
    mock_vs.search.return_value = {
        "ids": [["msg_123"]],
        "distances": [[0.05]],  # 0.95 similarity
    }

    is_dup, dup_id, score = await service.check_semantic_duplicate("test", [0.1, 0.2])
    logger.info(f"Result: is_dup={is_dup}, score={score:.4f}, id={dup_id}")

    if is_dup and score > 0.90:
        logger.info("✓ Correctly identified duplicate")
    else:
        logger.error(f"❌ Failed: Did not identify duplicate (Score: {score})")

    # Scenario C: Low similarity (Not duplicate)
    logger.info("\n4. Testing Scenario: Similar but Different")
    mock_vs.search.return_value = {
        "ids": [["msg_456"]],
        "distances": [[0.30]],  # 0.70 similarity
    }

    is_dup, dup_id, score = await service.check_semantic_duplicate("test", [0.1, 0.2])
    logger.info(f"Result: is_dup={is_dup}, score={score:.4f}")

    if not is_dup:
        logger.info("✓ Correctly identified as non-duplicate (below threshold)")
    else:
        logger.error("❌ Failed: False positive")

    logger.info("\nTEST COMPLETED")


if __name__ == "__main__":
    setup_logging()
    asyncio.run(test_semantic_duplicate_logic())
