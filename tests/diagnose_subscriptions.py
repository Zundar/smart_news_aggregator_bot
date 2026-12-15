"""Диагностика таблиц sources, subscriptions и users."""

import asyncio
import io
import sys

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from sqlalchemy import select

from database.models import Source, Subscription, User
from database.session import get_session


async def diagnose() -> None:
    print("=" * 50)
    print("📊 ДИАГНОСТИКА БАЗЫ ДАННЫХ")
    print("=" * 50)

    async with get_session() as session:
        # Sources
        print("\n📢 ИСТОЧНИКИ (sources):")
        sources_result = await session.execute(select(Source))
        sources = sources_result.scalars().all()
        for s in sources:
            print(
                f"  id={s.id}, source_id={s.source_id}, title='{s.title}', username='{s.username}'"
            )

        # Users
        print("\n👤 ПОЛЬЗОВАТЕЛИ (users):")
        users_result = await session.execute(select(User))
        users = users_result.scalars().all()
        for u in users:
            print(f"  id={u.id}, user_id={u.user_id}, is_subscribed={u.is_subscribed}")

        # Subscriptions
        print("\n🔗 ПОДПИСКИ (subscriptions):")
        subs_result = await session.execute(select(Subscription))
        subs = subs_result.scalars().all()
        if not subs:
            print("  (пусто)")
        for sub in subs:
            print(f"  id={sub.id}, user_fk={sub.user_fk}, source_fk={sub.source_fk}")

    print("\n" + "=" * 50)


if __name__ == "__main__":
    asyncio.run(diagnose())
