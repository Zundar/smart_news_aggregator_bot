"""
Image utilities for adding overlays to photos.
"""

from io import BytesIO
from typing import cast

from PIL import Image, ImageDraw, ImageFont

from core.config import config


def add_photo_count_overlay(
    photo_bytes: bytes,
    current: int,
    total: int,
) -> bytes:
    """
    Add "1 из 4" style overlay to bottom-right corner of image.

    Args:
        photo_bytes: Original image bytes
        current: Current photo number (1-based)
        total: Total number of photos

    Returns:
        Modified image bytes with overlay
    """
    if total <= 1:
        return photo_bytes

    try:
        # Open image
        img = cast(Image.Image, Image.open(BytesIO(photo_bytes)))

        # Convert to RGB if necessary
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")

        draw = ImageDraw.Draw(img)

        # Text to overlay
        text = f"{current} из {total}"

        # Use font size from config
        font_size = config.media.overlay_font_size

        try:
            # Try to load a system font
            font: ImageFont.FreeTypeFont | ImageFont.ImageFont = ImageFont.truetype(
                "arial.ttf", font_size
            )
        except OSError:
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", font_size)
            except OSError:
                # Fallback to default font
                font = ImageFont.load_default()

        # Get text bounding box
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        # Position: bottom-right corner with padding (raised higher)
        padding_right = 15
        padding_bottom = config.media.overlay_y_offset  # Raised higher from bottom
        bg_padding = 8
        x = img.width - text_width - padding_right - bg_padding * 2
        y = img.height - text_height - padding_bottom - bg_padding * 2

        # Draw semi-transparent background
        bg_box = [
            x - bg_padding,
            y - bg_padding,
            x + text_width + bg_padding,
            y + text_height + bg_padding,
        ]

        # Create overlay for semi-transparent background
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        overlay_draw.rounded_rectangle(bg_box, radius=8, fill=(0, 0, 0, 180))

        # Composite
        img = img.convert("RGBA")
        img = Image.alpha_composite(img, overlay)
        img = img.convert("RGB")

        # Draw text
        draw = ImageDraw.Draw(img)
        draw.text((x, y), text, font=font, fill=(255, 255, 255))

        # Save to bytes
        output = BytesIO()
        img.save(output, format="JPEG", quality=90)
        output.seek(0)
        return output.read()

    except Exception:
        # On any error, return original image
        return photo_bytes


__all__ = ["add_photo_count_overlay"]
