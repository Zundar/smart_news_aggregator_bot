import os
import sys

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.logger import logger, setup_logging
from ml.scoring import AdScorer, MemeScorer, ScoringResult


def test_improved_giveaway_detection() -> tuple[ScoringResult, ScoringResult]:
    """
    Test improved giveaway detection after adding new keywords and patterns
    """

    logger.info("=" * 80)
    logger.info("TEST: Improved Giveaway Detection")
    logger.info("=" * 80)

    # Original problematic text
    test_text = """**SUTKI** do polnogo dzhingl bells — da, cherez chasa mi ob'yavim rezultaty **ROZYGRISHA**.

U vas eshe est' vremya pouchastvovat' i viigrat' **iPhone 17 Pro Max 256 GB**, **PlayStation 5 Slim Digital** ili **fen Dyson Supersonic**.

**TRI PROSTIH deistviya:**

• Podpisat'sya na [Bekdor.](https://t.me/whackdoor)
• Podpisat'sya na [iPoint.](https://t.me/+OaV6eWOpk3EyZWFi)
• Prozhat' "**UCHASTVOVAT'**" pod [etim postom.](https://t.me/whackdoor/24392)

Eshe raz: **22 dekabrya, 12:00** — podvodim **ITOGI**! Uspevaite."""

    logger.info("\nTesting improved scoring...")

    scorer = AdScorer()
    meme_scorer = MemeScorer()

    # Test both scenarios
    result_direct = scorer.score(test_text, source_username=None)
    result_channel = scorer.score(test_text, source_username="whackdoor")
    meme_scorer.score(test_text, has_image=False, photo_count=0)

    logger.info("\nRESULTS:")
    logger.info(
        f"Direct message - Ad Score: {result_direct.total_score:.2f}, Verdict: {result_direct.verdict}"
    )
    logger.info(
        f"Channel message - Ad Score: {result_channel.total_score:.2f}, Verdict: {result_channel.verdict}"
    )

    logger.info("\nSIGNALS (Direct):")
    for signal in result_direct.reasons:
        logger.info(f"  • {signal}")

    # Check if now detected as promo
    is_improved = result_direct.total_score >= 0.5  # spam_threshold is usually 0.5

    logger.info(f"\nIMPROVEMENT: {'YES' if is_improved else 'NO'}")
    logger.info(f"Score threshold: {0.5}")
    logger.info(f"Current score: {result_direct.total_score:.2f}")

    if not is_improved:
        logger.info("\nAdditional recommendations:")
        logger.info("• Consider lowering spam_threshold for giveaway content")
        logger.info("• Add more brand recognition patterns")
        logger.info("• Increase weight for multiple links + CTA combination")

    return result_direct, result_channel


if __name__ == "__main__":
    # Setup logging for test output
    setup_logging()

    logger.info("Starting test_improved_giveaway_detection...")
    test_improved_giveaway_detection()
    logger.info("Test completed.")
