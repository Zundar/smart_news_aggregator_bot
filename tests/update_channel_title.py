"""Обновление названия канала ecodriftnews."""

import asyncio
import io
import sys

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from sqlalchemy import update

from database.models import Source
from database.session import get_session


async def update_title() -> None:
    print("🔧 Обновление названия канала ecodriftnews...")

    async with get_session() as session:
        stmt = (
            update(Source).where(Source.username == "ecodriftnews").values(title="Eco Drift News")
        )
        result = await session.execute(stmt)
        updated = int(getattr(result, "rowcount", 0) or 0)
        print(f"   Обновлено: {updated}")

    print("✅ Готово!")


if __name__ == "__main__":
    asyncio.run(update_title())
