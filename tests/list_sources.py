import asyncio
import io
import sys

from sqlalchemy import select

from database.models import Source
from database.session import get_session

# Fix console encoding for Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


async def list_sources() -> None:
    async with get_session() as session:
        stmt = select(Source)
        result = await session.execute(stmt)
        sources = result.scalars().all()
        print(f"Total sources: {len(sources)}")
        for s in sources:
            print(f" - ID={s.source_id}, Username={s.username}, Title={s.title}")


if __name__ == "__main__":
    asyncio.run(list_sources())
