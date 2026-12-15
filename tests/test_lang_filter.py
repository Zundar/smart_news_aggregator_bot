from __future__ import annotations

import re


def filter_logic(text: str | None, filter_enabled: bool) -> bool:
    if not text:
        return True  # Show

    if len(text) > 60 and filter_enabled:
        if not re.search(r"[Ð°-ÑÐ-Ð¯Ñ‘Ð]", text):
            return False  # Filter out

    return True  # Show


# Test cases
test_cases: list[tuple[str, str, bool, bool]] = [
    ("Short English", "Hello world!", True, True),
    (
        "Long English",
        "This is a very long text in English that has no Russian characters at all and it is definitely longer than sixty characters.",
        True,
        False,
    ),
    (
        "Long English Filter Disabled",
        "This is a very long text in English that has no Russian characters at all and it is definitely longer than sixty characters.",
        False,
        True,
    ),
    (
        "Long Russian",
        "Ð­Ñ‚Ð¾ Ð¾Ñ‡ÐµÐ½ÑŒ Ð´Ð»Ð¸Ð½Ð½Ñ‹Ð¹ Ñ‚ÐµÐºÑÑ‚ Ð½Ð° Ñ€ÑƒÑÑÐºÐ¾Ð¼ ÑÐ·Ñ‹ÐºÐµ, Ð² ÐºÐ¾Ñ‚Ð¾Ñ€Ð¾Ð¼ Ñ‚Ð¾Ñ‡Ð½Ð¾ ÐµÑÑ‚ÑŒ ÐºÐ¸Ñ€Ð¸Ð»Ð»Ð¸Ñ†Ð° Ð¸ Ð¾Ð½ Ð´Ð»Ð¸Ð½Ð½ÐµÐµ ÑˆÐµÑÑ‚Ð¸Ð´ÐµÑÑÑ‚Ð¸ ÑÐ¸Ð¼Ð²Ð¾Ð»Ð¾Ð².",
        True,
        True,
    ),
    (
        "Mixed Language",
        "This is a long text but it contains one Russian letter: Ñ. So it should be shown.",
        True,
        True,
    ),
]


def main() -> None:
    print("--- Testing Language Filter Logic ---")
    for name, text, enabled, expected in test_cases:
        result = filter_logic(text, enabled)
        status = "PASS" if result == expected else "FAIL"
        print(f"[{status}] {name}: len={len(text)}, filter={enabled}, show={result}")

    if all(filter_logic(text, enabled) == expected for _, text, enabled, expected in test_cases):
        print("\nâœ… All logic tests passed!")
    else:
        print("\nâŒ Some tests failed!")


if __name__ == "__main__":
    main()
