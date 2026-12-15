import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import feedparser
import pytest
from bs4 import BeautifulSoup


def main() -> None:
    """Manual network diagnostic; importing this module has no side effects."""
    feed = feedparser.parse("https://rsshub.cups.moe/telegram/channel/whackdoor")

    for entry in feed.entries:
        soup = BeautifulSoup(entry.summary, "html.parser")

        text = soup.get_text("\n", strip=True)

        images = [img["src"] for img in soup.find_all("img")]
        videos = [v["src"] for v in soup.find_all("video")]
        links = [a["href"] for a in soup.find_all("a")]

        print("POST URL:", entry.link)
        print("DATE:", entry.published)
        print("TEXT:", text)
        print("IMAGES:", images)
        print("VIDEOS:", videos)
        print("LINKS:", links)
        print("=" * 60)


def test_import_is_inert_and_manual_diagnostic_renders(capsys: pytest.CaptureFixture[str]) -> None:
    stdout = sys.stdout
    with patch("feedparser.parse", side_effect=AssertionError("network during import")):
        runpy.run_path(str(Path(__file__)))
    assert sys.stdout is stdout
    entry = SimpleNamespace(
        summary='<p>Example</p><img src="image.png"><video src="video.mp4"></video><a href="https://example.com">Link</a>',
        link="https://example.com/post",
        published="2026-09-06",
    )
    with patch("feedparser.parse", return_value=SimpleNamespace(entries=[entry])):
        main()
    output = capsys.readouterr().out
    for expected in (
        "POST URL: https://example.com/post",
        "DATE: 2026-09-06",
        "TEXT: Example",
        "IMAGES: ['image.png']",
        "VIDEOS: ['video.mp4']",
        "LINKS: ['https://example.com']",
    ):
        assert expected in output


if __name__ == "__main__":
    main()
