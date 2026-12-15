from aiogram import Bot
from bs4 import BeautifulSoup

# Notification Bot Reference
_aiogram_bot: Bot | None = None


def set_aiogram_bot(bot: Bot) -> None:
    """Set aiogram bot reference."""
    global _aiogram_bot
    _aiogram_bot = bot


def get_aiogram_bot() -> Bot | None:
    return _aiogram_bot


def escape_html(text: str) -> str:
    """Escape HTML special characters to prevent parsing errors."""
    if not text:
        return text
    text = text.replace("&", "&amp;")
    text = text.replace("<", "&lt;")
    text = text.replace(">", "&gt;")
    return text


def convert_markdown_to_html(text: str) -> str:
    """Convert Markdown formatting to HTML and escape other special chars."""
    import re

    if not text:
        return text

    # Supported Telegram HTML tags to protect from escaping
    protected_tag_patterns = [
        r"</?a(?: [^>]*)?>",
        r"</?b>",
        r"</?strong>",
        r"</?i>",
        r"</?em>",
        r"</?u>",
        r"</?ins>",
        r"</?s>",
        r"</?strike>",
        r"</?del>",
        r"</?code(?: [^>]*)?>",
        r"</?pre(?: [^>]*)?>",
        r"</?span(?: [^>]*)?>",
        r"</?tg-emoji(?: [^>]*)?>",
        r"</?tg-spoiler(?: [^>]*)?>",
        r"</?blockquote(?: [^>]*)?>",
        r"&[a-zA-Z0-9#]+;",
    ]
    all_protected_pattern = "|".join(protected_tag_patterns)

    # Placeholder mechanism
    tag_placeholder = "___TAG_PLH___"
    protected_tags = []

    def save_tag(match: "re.Match[str]") -> str:
        protected_tags.append(match.group(0))
        return f"{tag_placeholder}{len(protected_tags) - 1}{tag_placeholder}"

    # Temporarily restore markdown links to place them as HTML links
    # This keeps compatibility with existing markdown content
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)

    # Save all protected tags
    text = re.sub(all_protected_pattern, save_tag, text, flags=re.IGNORECASE)

    # Now escape HTML in the rest of the text
    text = text.replace("&", "&amp;")
    text = text.replace("<", "&lt;")
    text = text.replace(">", "&gt;")

    # Restore protected tags
    for i, tag in enumerate(protected_tags):
        text = text.replace(f"{tag_placeholder}{i}{tag_placeholder}", tag)

    # Remove ** and __ if they were used for bold (since we might have mixed content)
    text = text.replace("**", "")
    text = text.replace("__", "")

    return text


def sanitize_html(html_content: str) -> str:
    """
    Sanitize HTML content for Telegram.
    - Removes unsupported tags (keeps content).
    - Removes unsupported attributes.
    - Converts <br> to newline.
    """
    if not html_content:
        return ""

    allowed_tags = {
        "a",
        "b",
        "strong",
        "i",
        "em",
        "u",
        "ins",
        "s",
        "strike",
        "del",
        "code",
        "pre",
        "blockquote",
        "tg-emoji",
        "tg-spoiler",
        "span",
    }

    allowed_attrs = {
        "a": ["href"],
        "tg-emoji": ["emoji-id"],
        "code": ["class"],
        "span": ["class"],
    }

    soup = BeautifulSoup(html_content, "html.parser")

    # 1. First pass: unwrap unsupported nested tags in restricted containers
    restrictive_containers = {"tg-emoji", "pre", "code"}
    for container_name in restrictive_containers:
        for container in soup.find_all(container_name):
            # Telegram doesn't allow tags inside these (except maybe some in pre/code, but strict is safer)
            # Unwrap all children tags, keeping text
            for child in container.find_all(True):
                child.unwrap()

    # 2. General cleanup
    for tag in soup.find_all(True):
        # Handle <br> specifically
        if tag.name == "br":
            tag.replace_with("\n")
            continue

        # Convert RSSHub quotes to blockquotes
        if tag.name == "div":
            classes = tag.get("class")
            class_list = classes if isinstance(classes, list) else []
            if any(cls in class_list for cls in ["rsshub-quote", "quote"]):
                tag.name = "blockquote"
                # Remove all attributes from the new blockquote
                tag.attrs = {}
                continue

        if tag.name not in allowed_tags:
            # Unwrap tag (keep content, remove tag)
            tag.unwrap()
            continue

        # Clean attributes
        current_attrs = list(tag.attrs.keys())
        allowed = allowed_attrs.get(tag.name, [])
        for attr in current_attrs:
            if attr not in allowed:
                del tag[attr]

    # 3. Last pass: Remove empty tags that are useless
    # (except br which is already gone, and img/input which we don't have)
    for tag in soup.find_all(allowed_tags):
        # Skip tags that usually carry visual meaning even if empty tokens (like tg-emoji)
        if tag.name in ("tg-emoji", "tg-spoiler", "br"):
            continue

        if not tag.get_text(strip=True) and not tag.contents:
            tag.decompose()

    return str(soup)
