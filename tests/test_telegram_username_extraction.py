from services.utils import extract_telegram_username


def test_extract_telegram_username_from_t_me_url() -> None:
    assert extract_telegram_username("https://t.me/memachh") == "memachh"


def test_extract_telegram_username_from_preview_url() -> None:
    assert extract_telegram_username("https://t.me/s/memachh/12345") == "memachh"


def test_extract_telegram_username_from_mention() -> None:
    assert extract_telegram_username("@memachh") == "memachh"


def test_extract_telegram_username_from_plain_username() -> None:
    assert extract_telegram_username("memachh") == "memachh"


def test_extract_telegram_username_rejects_invite_links() -> None:
    assert extract_telegram_username("https://t.me/joinchat/AAAAAEXAMPLE") is None
