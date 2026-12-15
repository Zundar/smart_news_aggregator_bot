from services.post_delivery import PostDeliveryService


def test_ensure_original_link_at_end_removes_body_source_links() -> None:
    delivery = PostDeliveryService()
    link_label = "\u041e\u0440\u0438\u0433\u0438\u043d\u0430\u043b \u043f\u043e\u0441\u0442\u0430"
    normalized_url = "https://t.me/test_channel/123"
    original_anchor = f'<a href="{normalized_url}">{link_label}</a>'

    content = f"Header\n\n{original_anchor}\n\nBody\n\n{normalized_url}"
    result = delivery._ensure_original_link_at_end(content, "https://t.me/s/test_channel/123")

    # The formatted anchor should be preserved, but the bare URL at the end should be removed
    assert result.endswith("Body")
    assert original_anchor in result


def test_ensure_original_link_at_end_keeps_content_without_url() -> None:
    delivery = PostDeliveryService()
    content = "Header\n\nBody"

    result = delivery._ensure_original_link_at_end(content, None)

    assert result == content


def test_cleanup_failed_video_artifacts_removes_failed_blockquote() -> None:
    delivery = PostDeliveryService()
    html = (
        "Hello\n"
        "<blockquote><b>Video is too big</b><br></blockquote>\n"
        '<a href="https://t.me/test_channel">@test_channel</a>'
    )

    result = delivery._cleanup_failed_video_artifacts(html)

    assert "Video is too big" not in result
    assert "<blockquote>" not in result
    assert "@test_channel" in result


def test_album_text_link_preview_options_disabled_when_album_complete() -> None:
    delivery = PostDeliveryService()
    opts = delivery._album_text_link_preview_options(
        partial_album=False,
        preview_url="https://t.me/test_channel/123",
    )

    assert opts.is_disabled is True
    assert opts.url is None


def test_album_text_link_preview_options_enabled_when_album_partial() -> None:
    delivery = PostDeliveryService()
    preview_url = "https://t.me/test_channel/123"
    opts = delivery._album_text_link_preview_options(
        partial_album=True,
        preview_url=preview_url,
    )

    assert opts.is_disabled is False
    assert opts.url == preview_url


def test_has_direct_media_extension_detects_expected_suffixes() -> None:
    delivery = PostDeliveryService()

    assert delivery._has_direct_media_extension("https://cdn.example.com/file.jpg", "photo") is True
    assert delivery._has_direct_media_extension("https://cdn.example.com/file.mp4", "video") is True
    assert delivery._has_direct_media_extension("https://example.com/post/123", "photo") is False


def test_matches_expected_media_content_type_accepts_octet_stream_with_known_extension() -> None:
    delivery = PostDeliveryService()

    assert (
        delivery._matches_expected_media_content_type(
            "photo",
            "application/octet-stream",
            "https://cdn.example.com/file.webp",
        )
        is True
    )


def test_matches_expected_media_content_type_rejects_html_page() -> None:
    delivery = PostDeliveryService()

    assert (
        delivery._matches_expected_media_content_type(
            "photo",
            "text/html; charset=utf-8",
            "https://example.com/post/123",
        )
        is False
    )


def test_should_force_media_download_for_telescope_hosts() -> None:
    delivery = PostDeliveryService()

    assert delivery._should_force_media_download("cdn4.telesco.pe") is True
    assert delivery._should_force_media_download("telesco.pe") is True
    assert delivery._should_force_media_download("pbs.twimg.com") is False
