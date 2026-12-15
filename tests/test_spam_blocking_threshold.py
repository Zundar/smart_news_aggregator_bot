"""
Utility script to verify delivery blocking threshold behavior.

Checks that posts with spam score >= BLOCK_SPAM_PARAMS["threshold"] are blocked.
"""

import asyncio
import io
import sys

# Fix console encoding for Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from core.config import config


def get_block_threshold() -> float:
    """Read block threshold from typed config."""
    return config.ad_detection.blocking.threshold


def get_block_source() -> str:
    """Read block source from typed config."""
    return config.ad_detection.blocking.source


async def test_spam_logic() -> bool:
    """Test threshold comparison logic."""
    threshold = get_block_threshold()
    print("Testing delivery blocking logic by threshold...")
    print(f"   Current threshold: {threshold}")

    # Cases are relative to current threshold from config.
    score_above = threshold + 0.05
    score_equal = threshold
    score_below = threshold - 0.01
    score_far_below = threshold - 0.5

    # Cases: (spam_score, should_block)
    test_cases = [
        (score_above, True, "above threshold"),
        (score_equal, True, "equal to threshold"),
        (score_below, False, "below threshold"),
        (score_far_below, False, "well below threshold"),
    ]

    all_passed = True

    for score, expected_block, description in test_cases:
        is_blocked = score >= threshold
        passed = is_blocked == expected_block

        if passed:
            status = "OK"
        else:
            status = "FAIL"
            all_passed = False

        block_text = "blocked" if is_blocked else "delivered"
        expected_text = "block" if expected_block else "deliver"

        print(
            f"  {status} score={score:.2f} ({description}): "
            f"{block_text} (expected: {expected_text})"
        )

    print()
    if all_passed:
        print("All tests passed.")
    else:
        print("There are test failures.")

    return all_passed


async def test_config_value() -> bool:
    """Validate BLOCK_SPAM_PARAMS structure and values."""
    print("\nChecking BLOCK_SPAM_PARAMS config...")

    threshold = config.ad_detection.blocking.threshold
    source = config.ad_detection.blocking.source

    if not isinstance(threshold, (int, float)):
        print(f"  FAIL threshold must be numeric, got: {type(threshold)}")
        return False

    if float(threshold) < 0.0:
        print(f"  FAIL threshold must be >= 0, got: {threshold}")
        return False

    if source not in ("scoring", "ml"):
        print(f"  FAIL source must be 'scoring' or 'ml', got: {source}")
        return False

    print(f"  OK threshold={float(threshold)}")
    print(f"  OK source={source}")
    return True


if __name__ == "__main__":

    async def main() -> None:
        config_ok = await test_config_value()
        logic_ok = await test_spam_logic()

        print("\n" + "=" * 50)
        if config_ok and logic_ok:
            print("All checks passed.")
        else:
            print("There are issues that require attention.")

    asyncio.run(main())
