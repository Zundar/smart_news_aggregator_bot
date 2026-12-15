"""Pure rendering helpers for Telegram rich-message delivery."""

import re
from dataclasses import dataclass
from html import escape
from urllib.parse import urlsplit

from aiogram.types import InputRichMessage, InputRichMessageMedia
from bs4 import BeautifulSoup
from bs4.element import Comment, NavigableString, PageElement, Tag

LEGACY_CAPTION_LIMIT = 1024
LEGACY_TEXT_LIMIT = 4096

# Canonical metadata line prefixes (scores, match, clone, reasons, media,
# link, and the "{icon} Type:" line). Exact enough to not catch body text
# that merely starts with an emoji.
METADATA_LINE_PREFIXES = (
    "📊 Ad:",
    "🎭 Meme:",
    "🎭 Type:",
    "🤖 p_ad:",
    "⭐ Match:",
    "♻️ <b>clone</b>",
    "🧠 Ad:",
    "📎 <b>Медиа:</b>",
    "🔗 <a href=",
    "🔥📢 Type:",
    "📢 Type:",
    "📚 Type:",
    "📝 Type:",
    "📄 Type:",
)
RICH_TEXT_LIMIT = 32_768
WORD_BOUNDARY_WINDOW = 80
RICH_BLOCK_LIMIT = 500
RICH_NESTING_LIMIT = 16
_MAX_INLINE_DEPTH = RICH_NESTING_LIMIT - 1

_ALLOWED_INLINE_TAGS = {
    "a",
    "b",
    "code",
    "del",
    "em",
    "i",
    "ins",
    "s",
    "strike",
    "strong",
    "tg-emoji",
    "tg-spoiler",
    "u",
}

_BOUNDARY_TAGS = {
    "article",
    "aside",
    "blockquote",
    "details",
    "div",
    "figcaption",
    "figure",
    "footer",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "main",
    "p",
    "pre",
    "section",
    "table",
    "tbody",
    "td",
    "tfoot",
    "th",
    "thead",
    "tr",
    "tg-collage",
    "tg-map",
    "tg-math-block",
    "tg-slideshow",
    "video",
    "audio",
}

_UNORDERED_LIST_LINE = re.compile(r"^[ \t]*[-*+][ \t]+(.+)$")
_ORDERED_LIST_LINE = re.compile(r"^[ \t]*[0-9]+[.)][ \t]+(.+)$")

_SAFE_TG_USER_LINK = re.compile(r"tg://user\?id=[0-9]+\Z", re.IGNORECASE)
_SAFE_MAILTO_LINK = re.compile(
    r"mailto:[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-z0-9.-]+\.[a-z]{2,63}\Z",
    re.IGNORECASE,
)
_SAFE_TEL_LINK = re.compile(r"tel:\+?[0-9][0-9(). -]{2,31}\Z", re.IGNORECASE)
_SOURCE_LINK_LABEL = "Оригинал поста"


def _is_safe_web_link(href: str) -> bool:
    parsed = urlsplit(href)
    return bool(
        parsed.scheme.lower() in {"http", "https"}
        and parsed.hostname
        and parsed.username is None
        and parsed.password is None
    )


@dataclass(frozen=True)
class RichDeliveryPlan:
    """Complete rich-message transport plan."""

    html: str
    media: list[InputRichMessageMedia]
    media_count: int
    rendered_text_length: int
    eligible: bool

    @property
    def rich_message(self) -> InputRichMessage:
        """Build the aiogram payload without duplicating renderer logic."""
        return InputRichMessage(html=self.html, media=self.media or None)


def visible_text_length(html: str) -> int:
    """Return Telegram-visible text length for an HTML fragment."""
    return len(BeautifulSoup(html, "html.parser").get_text())


def sanitize_rich_text_html(html: str) -> str:
    """Return safe inline HTML and newline tokens for trusted block rendering."""
    soup = BeautifulSoup(html, "html.parser")

    def render_children(tag: Tag | BeautifulSoup, depth: int) -> str:
        return "".join(render_node(child, depth) for child in tag.children)

    def render_list(tag: Tag, ordered: bool) -> str:
        items: list[str] = []
        for index, item in enumerate(tag.find_all("li", recursive=False), start=1):
            item_html = render_children(item, 1).strip("\n")
            marker = f"{index}. " if ordered else "- "
            items.append(f"{marker}{item_html}")
        if not items:
            return f"{render_children(tag, 0)}\n\n"
        return f"{'\n'.join(items)}\n\n"

    def render_node(node: PageElement, depth: int) -> str:
        if isinstance(node, Comment):
            return ""
        if isinstance(node, NavigableString):
            text = str(node).replace("\r\n", "\n").replace("\r", "\n")
            return escape(text, quote=False)
        if not isinstance(node, Tag):
            return ""

        name = node.name.lower()
        if name in {"script", "style", "noscript"}:
            return ""
        if name == "br":
            return "\n"
        if name == "ul":
            return render_list(node, ordered=False)
        if name == "ol":
            return render_list(node, ordered=True)
        if name == "li":
            item_html = render_children(node, 0).strip("\n")
            return f"- {item_html}\n"
        if name == "blockquote":
            content = render_children(node, 0).strip("\n")
            return f"<blockquote>{content}</blockquote>" if content else ""
        if name in _BOUNDARY_TAGS:
            content = render_children(node, 0).strip("\n")
            return f"{content}\n\n" if content else "\n\n"
        if name == "img" or name == "input":
            return ""

        output_name = name
        attrs = ""
        if name == "span":
            if node.attrs != {"class": ["tg-spoiler"]}:
                return render_children(node, depth)
            output_name = "tg-spoiler"
        elif name == "a":
            href = str(node.get("href", ""))
            safe_special_link = bool(
                _SAFE_TG_USER_LINK.fullmatch(href)
                or _SAFE_MAILTO_LINK.fullmatch(href)
                or _SAFE_TEL_LINK.fullmatch(href)
            )
            if not (_is_safe_web_link(href) or safe_special_link):
                return render_children(node, depth)
            attrs = f' href="{escape(href, quote=True)}"'
        elif name == "tg-emoji":
            emoji_id = str(node.get("emoji-id", ""))
            if not emoji_id.isdecimal():
                return render_children(node, depth)
            attrs = f' emoji-id="{emoji_id}"'
        elif name not in _ALLOWED_INLINE_TAGS:
            return render_children(node, depth)

        content = render_children(node, depth + 1)
        if depth >= _MAX_INLINE_DEPTH:
            return content
        return f"<{output_name}{attrs}>{content}</{output_name}>"

    return render_children(soup, 0).strip("\n")


def _prepare_source_suffix(content_html: str, source_url: str | None) -> tuple[str, str]:
    if not source_url or not _is_safe_web_link(source_url):
        return content_html, ""

    soup = BeautifulSoup(content_html, "html.parser")
    for anchor in list(soup.find_all("a")):
        if anchor.get("href") != source_url:
            continue
        previous = anchor.previous_sibling
        if isinstance(previous, NavigableString):
            marker_removed = re.sub(r"(?:^|\n)[ \t]*🔗[ \t]*\Z", "", str(previous))
            previous.replace_with(marker_removed)
        label = anchor.get_text(strip=True)
        if label and label not in {source_url, _SOURCE_LINK_LABEL}:
            anchor.unwrap()
        else:
            anchor.decompose()

    escaped_url = re.escape(source_url)
    wrapped_url = re.compile(
        rf"(?:\([ \t]*{escaped_url}[ \t]*\)|"
        rf"\[[ \t]*{escaped_url}[ \t]*\]|"
        rf"\{{[ \t]*{escaped_url}[ \t]*\}})[.,;:!?]?(?=\s|$)"
    )
    bare_url = re.compile(rf"(?<![\w/?#=&%+.-]){escaped_url}(?:[.,;:!?](?=\s|$))?(?=\s|$)")
    for node in list(soup.find_all(string=True)):
        value = wrapped_url.sub("", str(node))
        value = bare_url.sub("", value)
        value = re.sub(r"[ \t]{2,}", " ", value)
        node.replace_with(value)

    for tag in reversed(soup.find_all(True)):
        if tag.name != "tg-emoji" and not tag.get_text() and not tag.find("tg-emoji"):
            tag.decompose()
    soup.smooth()
    for node in list(soup.find_all(string=True)):
        node.replace_with(re.sub(r"[ \t]{2,}", " ", str(node)))

    suffix = f'🔗 <a href="{escape(source_url, quote=True)}">{_SOURCE_LINK_LABEL}</a>'
    return soup.decode_contents().strip(), suffix


def _split_inline_lines(html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")

    def combine(parts: list[list[str]]) -> list[str]:
        lines = [""]
        for part in parts:
            lines[-1] += part[0]
            lines.extend(part[1:])
        return lines

    def split_node(node: PageElement) -> list[str]:
        if isinstance(node, NavigableString):
            return [escape(part, quote=False) for part in str(node).split("\n")]
        if not isinstance(node, Tag):
            return [""]
        inner = combine([split_node(child) for child in node.children])
        if node.name == "a":
            href = escape(str(node.get("href", "")), quote=True)
            start = f'<a href="{href}">'
        elif node.name == "tg-emoji":
            emoji_id = str(node.get("emoji-id", ""))
            start = f'<tg-emoji emoji-id="{emoji_id}">'
        else:
            start = f"<{node.name}>"
        end = f"</{node.name}>"
        return [f"{start}{line}{end}" if line else "" for line in inner]

    return combine([split_node(child) for child in soup.children])


def _trusted_paragraph(fragment: str) -> str:
    lines = _split_inline_lines(fragment.strip("\n"))
    return f"<p>{'<br/>'.join(lines)}</p>" if any(lines) else ""


def _render_inline_body_blocks(body_html: str) -> list[tuple[str, int, str]]:
    lines = _split_inline_lines(body_html.strip("\n"))
    blocks: list[tuple[str, int, str]] = []
    paragraph: list[str] = []
    list_kind: str | None = None
    list_items: list[str] = []
    blank_run = 0

    def flush_paragraph() -> None:
        if not paragraph:
            return
        inner = "<br/>".join(paragraph)
        blocks.append((f"<p>{inner}</p>", 1, inner))
        paragraph.clear()

    def flush_list() -> None:
        nonlocal list_kind
        if not list_kind:
            return
        items_html = "".join(f"<li>{item}</li>" for item in list_items)
        fallback_markers = (
            [f"{index}. " for index in range(1, len(list_items) + 1)]
            if list_kind == "ol"
            else ["• "] * len(list_items)
        )
        fallback = "<br/>".join(
            f"{marker}{item}" for marker, item in zip(fallback_markers, list_items, strict=True)
        )
        blocks.append((f"<{list_kind}>{items_html}</{list_kind}>", 1 + len(list_items), fallback))
        list_kind = None
        list_items.clear()

    def flush_active() -> None:
        flush_paragraph()
        flush_list()

    for line in lines:
        if not line.strip():
            flush_active()
            blank_run += 1
            continue

        if blank_run:
            for _ in range(max(0, blank_run - 1)):
                blocks.append(("<p><br/></p>", 1, "<br/>"))
            blank_run = 0

        unordered = _UNORDERED_LIST_LINE.fullmatch(line)
        ordered = _ORDERED_LIST_LINE.fullmatch(line)
        marker_kind = "ul" if unordered else "ol" if ordered else None
        if marker_kind:
            flush_paragraph()
            if list_kind and list_kind != marker_kind:
                flush_list()
            list_kind = marker_kind
            match = unordered or ordered
            assert match is not None
            list_items.append(match.group(1))
            continue

        if list_kind and list_items and line[:1] in {" ", "\t"}:
            list_items[-1] = f"{list_items[-1]}<br/>{line.lstrip()}"
            continue

        flush_list()
        paragraph.append(line)

    flush_active()
    return blocks


def _render_body_blocks(body_html: str) -> list[tuple[str, int, str]]:
    soup = BeautifulSoup(body_html.strip("\n"), "html.parser")
    blocks: list[tuple[str, int, str]] = []
    inline_parts: list[str] = []
    follows_quote = False

    def flush_inline(*, precedes_quote: bool = False) -> None:
        nonlocal follows_quote
        if not inline_parts:
            return
        raw = "".join(inline_parts)
        inline_parts.clear()
        content = raw.strip("\n")
        leading_newlines = len(raw) - len(raw.lstrip("\n"))
        trailing_newlines = len(raw) - len(raw.rstrip("\n"))

        if not content:
            if follows_quote and precedes_quote:
                blocks.extend([("<p><br/></p>", 1, "<br/>")] * max(0, leading_newlines - 2))
            follows_quote = False
            return
        if follows_quote:
            blocks.extend([("<p><br/></p>", 1, "<br/>")] * max(0, leading_newlines - 2))
        blocks.extend(_render_inline_body_blocks(content))
        if precedes_quote:
            blocks.extend([("<p><br/></p>", 1, "<br/>")] * max(0, trailing_newlines - 2))
        follows_quote = False

    for node in soup.children:
        if not isinstance(node, Tag) or node.name != "blockquote":
            inline_parts.append(str(node))
            continue

        flush_inline(precedes_quote=True)
        for nested in list(node.find_all("blockquote")):
            nested.unwrap()
        lines = _split_inline_lines(node.decode_contents().strip("\n"))
        inner = "<br/>".join(lines)
        if inner:
            blocks.append((f"<blockquote>{inner}</blockquote>", 1, inner))
            follows_quote = True

    flush_inline()
    return blocks


def _fit_body_block_budget(blocks: list[tuple[str, int, str]], budget: int) -> list[str]:
    if sum(block_count for _, block_count, _ in blocks) <= budget:
        return [html for html, _, _ in blocks]

    fitted: list[str] = []
    used = 0
    for index, (html, block_count, _) in enumerate(blocks):
        if used + block_count <= budget - 1:
            fitted.append(html)
            used += block_count
            continue
        collapsed = "<br/><br/>".join(fallback for _, _, fallback in blocks[index:])
        fitted.append(f"<p>{collapsed}</p>")
        break
    return fitted


def _truncate_trusted_blocks(html: str, max_length: int) -> str:
    if max_length <= 0:
        return ""
    truncated, was_truncated = truncate_html(html, max_length)
    if not was_truncated:
        return truncated

    soup = BeautifulSoup(truncated, "html.parser")
    trailing = soup.contents[-1] if soup.contents else None
    if isinstance(trailing, NavigableString) and str(trailing) == "...":
        trailing.extract()
        containers = soup.find_all(["p", "li", "blockquote"])
        if containers:
            containers[-1].append(NavigableString("..."))
        else:
            soup.append(NavigableString("..."))
    return soup.decode_contents()


def _split_canonical_sections(content_html: str) -> tuple[str, str, str, str]:
    sections = content_html.split("\n\n", 2)
    header = sections[0].strip("\n")
    metadata = sections[1].strip("\n") if len(sections) > 1 else ""
    body = sections[2].strip("\n") if len(sections) > 2 else ""
    if not metadata.startswith(METADATA_LINE_PREFIXES):
        # No metadata section (non-admin without diagnostics): everything
        # after the header is body.
        metadata = ""
        body = "\n\n".join(sections[1:]).strip("\n")
    metadata_lines: list[str] = []
    media_lines: list[str] = []
    for line in metadata.split("\n"):
        if not line.strip():
            continue
        if BeautifulSoup(line, "html.parser").get_text().lstrip().startswith("📎"):
            media_lines.append(line)
        else:
            metadata_lines.append(line)
    return header, "\n".join(metadata_lines), "\n".join(media_lines), body


def truncate_html(html: str, max_length: int) -> tuple[str, bool]:
    """Truncate visible HTML text without breaking tags or entities."""
    if not html or visible_text_length(html) <= max_length:
        return html, False

    source = BeautifulSoup(html, "html.parser")
    result = BeautifulSoup("", "html.parser")
    current_length = 0
    limit_reached = False
    effective_limit = max(1, max_length - 3)
    visible_prefix = source.get_text()[:effective_limit]
    boundary = max(
        (match.start() for match in re.finditer(r"\s", visible_prefix)),
        default=-1,
    )
    target_length = (
        boundary
        if boundary >= max(1, len(visible_prefix) - WORD_BOUNDARY_WINDOW)
        else effective_limit
    )

    def walk(node: PageElement, parent: Tag | BeautifulSoup) -> None:
        nonlocal current_length, limit_reached
        if limit_reached:
            return
        if current_length >= target_length:
            limit_reached = True
            return
        if isinstance(node, NavigableString):
            text = str(node)
            remaining = target_length - current_length
            if len(text) <= remaining:
                parent.append(NavigableString(text))
                current_length += len(text)
                return
            if remaining > 0:
                parent.append(NavigableString(text[:remaining]))
                current_length += remaining
            limit_reached = True
            return
        if isinstance(node, Tag):
            new_tag = result.new_tag(node.name)
            new_tag.attrs = dict(node.attrs)
            parent.append(new_tag)
            for child in node.children:
                walk(child, new_tag)
                if limit_reached:
                    break

    for child in source.children:
        walk(child, result)
        if limit_reached:
            break
    result.append(NavigableString("..."))
    return result.decode_contents(), True


def build_rich_plan(
    content_html: str,
    media: list[InputRichMessageMedia],
    media_kinds: list[str],
    *,
    source_url: str | None = None,
) -> RichDeliveryPlan:
    """Render trusted media bindings and canonical text into one rich message."""
    header, metadata, media_line, body = _split_canonical_sections(content_html)
    cleaned_sections: list[str] = []
    source_suffix = ""
    inline_source = any(
        anchor.get("href") == source_url and anchor.get_text() == "↗ пост"
        for anchor in BeautifulSoup(header, "html.parser").find_all("a")
    )
    for index, section in enumerate((header, metadata, media_line, body)):
        section = sanitize_rich_text_html(section)
        cleaned, suffix = (
            (section, "")
            if inline_source and index == 0
            else _prepare_source_suffix(section, source_url)
        )
        cleaned_sections.append(cleaned)
        source_suffix = "" if inline_source else source_suffix or suffix
    header, metadata, media_line, body = cleaned_sections
    blocks = [
        (
            f'<img src="tg://photo?id=m{index}"/>'
            if kind == "photo"
            else f'<video src="tg://video?id=m{index}"></video>'
        )
        for index, kind in enumerate(media_kinds)
    ]
    if len(blocks) > 1:
        media_html = f"<tg-collage>{''.join(blocks)}</tg-collage>"
        media_block_count = 1 + len(blocks)
    else:
        media_html = "".join(blocks)
        media_block_count = len(blocks)

    text_blocks = [
        block
        for block in (
            _trusted_paragraph(header),
            _trusted_paragraph(metadata),
            _trusted_paragraph(media_line),
        )
        if block
    ]
    source_block = _trusted_paragraph(source_suffix)
    fixed_block_count = media_block_count + len(text_blocks) + int(bool(source_block))
    body_blocks = _fit_body_block_budget(
        _render_body_blocks(body), RICH_BLOCK_LIMIT - fixed_block_count
    )
    text_html = _truncate_trusted_blocks(
        "".join(text_blocks),
        RICH_TEXT_LIMIT - visible_text_length(source_block),
    )
    body_html = _truncate_trusted_blocks(
        "".join(body_blocks),
        RICH_TEXT_LIMIT - visible_text_length(text_html + source_block),
    )
    content_html = f"{text_html}{source_block}{body_html}"
    html = f"{media_html}{content_html}" if media_html else content_html
    return RichDeliveryPlan(
        html=html,
        media=media,
        media_count=len(media),
        rendered_text_length=visible_text_length(content_html),
        eligible=True,
    )


__all__ = [
    "LEGACY_CAPTION_LIMIT",
    "LEGACY_TEXT_LIMIT",
    "RICH_TEXT_LIMIT",
    "RICH_BLOCK_LIMIT",
    "RICH_NESTING_LIMIT",
    "WORD_BOUNDARY_WINDOW",
    "RichDeliveryPlan",
    "build_rich_plan",
    "sanitize_rich_text_html",
    "truncate_html",
    "visible_text_length",
]
