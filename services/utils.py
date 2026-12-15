import hashlib
import html as html_lib
import re

from bs4 import BeautifulSoup

TELEGRAM_LINK_RE = re.compile(
    r"^(?:https?://)?(?:t|telegram)\.me/(?P<path>[^?#]+)",
    re.IGNORECASE,
)
TELEGRAM_USERNAME_RE = re.compile(r"^[A-Za-z0-9_]+$")
TELEGRAM_RESERVED_SEGMENTS: set[str] = {"joinchat", "c"}


def get_numeric_id(post_id: str) -> int:
    """
    Get a numeric ID from a string post ID (URL, GUID, etc).
    If the post_id is already numeric, returns it as an int.
    Otherwise returns a stable 31-bit positive hash.

    This must be consistent across polling and delivery services.
    """
    try:
        if isinstance(post_id, int):
            return post_id
        return int(post_id)
    except (ValueError, TypeError):
        # Use hash of post_id for non-numeric IDs (URLs, guids)
        hash_bytes = hashlib.md5(str(post_id).encode()).digest()
        # Use first 8 bytes as int (positive) and fit into 31-bit for safety
        return int.from_bytes(hash_bytes[:8], "big") % (2**31)


def normalize_telegram_url(url: str | None) -> str | None:
    """
    Normalize Telegram URLs by removing the "/s/" segment used by web preview links.

    Example:
        https://t.me/s/whackdoor/25816 -> https://t.me/whackdoor/25816
    """
    if not url or "t.me/s/" not in url:
        return url

    return re.sub(r"(https?://t\.me)/s/", r"\1/", url, count=1)


def extract_telegram_username(value: str) -> str | None:
    """
    Extract Telegram username from @mention, plain username, or Telegram URL.

    Supported examples:
        @channel
        channel
        https://t.me/channel
        https://t.me/s/channel/123
    """
    raw_value = value.strip()
    if not raw_value:
        return None

    if raw_value.startswith("@"):
        username = raw_value[1:].strip()
        return username or None

    link_match = TELEGRAM_LINK_RE.match(raw_value)
    if link_match:
        path = link_match.group("path").strip("/")
        if not path:
            return None

        segments = [segment for segment in path.split("/") if segment]
        if not segments:
            return None

        first_segment = segments[0].lower()
        if first_segment == "s" and len(segments) > 1:
            candidate = segments[1]
        elif first_segment in TELEGRAM_RESERVED_SEGMENTS:
            return None
        else:
            candidate = segments[0]
    else:
        candidate = raw_value

    username = candidate.lstrip("@").split("?", maxsplit=1)[0].split("#", maxsplit=1)[0]
    if not username:
        return None
    if not TELEGRAM_USERNAME_RE.fullmatch(username):
        return None
    return username


def normalize_analysis_text(html_text: str | None) -> str:
    """
    Normalize HTML text for analysis, deduplication, and embeddings.

    - Uses BeautifulSoup (not regex) for robust HTML parsing
    - Retains visible text of links while discarding hrefs and HTML markup
    - Strips standalone and service URLs
    - Decodes HTML entities
    - Normalizes whitespace and linebreaks
    """
    if not html_text or not html_text.strip():
        return ""

    soup = BeautifulSoup(html_text, "html.parser")

    # Remove non-content tags
    for tag in soup.find_all(["script", "style", "noscript"]):
        tag.decompose()

    # Convert line breaks and ensure block tags introduce newlines
    for br in soup.find_all("br"):
        br.replace_with("\n")

    for tag in soup.find_all(
        ["p", "div", "blockquote", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"]
    ):
        tag.insert_before("\n")
        tag.insert_after("\n")

    # Extract visible text (automatically drops hrefs/tags and decodes standard entities)
    text = soup.get_text()

    # Unescape any remaining HTML entities and normalize non-breaking spaces
    text = html_lib.unescape(text)
    text = text.replace("\xa0", " ")

    # Remove standalone / service URLs from plain text
    text = re.sub(r"https?://\S+|t\.me/\S+", "", text)

    # Normalize whitespace and linebreaks
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


__all__ = [
    "extract_telegram_username",
    "get_numeric_id",
    "normalize_analysis_text",
    "normalize_telegram_url",
]
