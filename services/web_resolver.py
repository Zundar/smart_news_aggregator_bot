"""
Web resolver for Telegram posts.
Used as a fallback when MTProto API fails to return content.
"""

import re

import httpx

from core.logger import logger


class WebResolver:
    """Resolves Telegram post content via public web interface."""

    @staticmethod
    async def get_post_content(username: str, post_id: int) -> dict[str, str | None] | None:
        """
        Fetch post content from public t.me link.

        Args:
            username: Channel username
            post_id: Message ID

        Returns:
            Dict with text and photo_url, or None if failed.
        """
        url = f"https://t.me/{username}/{post_id}"

        try:
            async with httpx.AsyncClient(follow_redirects=True, timeout=10.0) as client:
                response = await client.get(url)

            if response.status_code != 200:
                logger.warning(f"Web fetch failed: {response.status_code}")
                return None

            html = response.text

            # Extract description (text)
            text = None
            desc_match = re.search(r'<meta property="og:description" content="([^"]+)"', html)
            if desc_match:
                import html as html_lib

                text = html_lib.unescape(desc_match.group(1))

            # Extract image
            photo_url = None
            img_match = re.search(r'<meta property="og:image" content="([^"]+)"', html)
            if img_match:
                photo_url = img_match.group(1)
                # Filter out default telegram logo images if needed,
                # but usually og:image is the post image.
                if "telegram.org/img/" in photo_url:
                    photo_url = None

            if not text and not photo_url:
                return None

            return {"text": text, "photo_url": photo_url}

        except Exception as e:
            logger.error(f"Web resolver error: {e}")
            return None
