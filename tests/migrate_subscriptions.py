"""
Миграция старых подписок в новую таблицу subscriptions.

1. Заменяет source_id=0 на NULL
2. Для всех is_subscribed=True пользователей создает подписки на все активные источники
"""

import asyncio
import io
import sys

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from sqlalchemy import select, update

from database.models import Source, Subscription, User
from database.session import get_session


async def migrate() -> None:
    print("🔧 Миграция старых подписок...")

    async with get_session() as session:
        # 1. Fix source_id=0 -> NULL
        print("\n1. Исправление source_id=0 -> NULL...")
        update_stmt = update(Source).where(Source.source_id == 0).values(source_id=None)
        update_result = await session.execute(update_stmt)
        updated = int(getattr(update_result, "rowcount", 0) or 0)
        print(f"   Обновлено источников: {updated}")

        # 2. Get all subscribed users
        print("\n2. Получение подписанных пользователей...")
        select_users_stmt = select(User).where(User.is_subscribed)
        users_result = await session.execute(select_users_stmt)
        users = users_result.scalars().all()
        print(f"   Найдено пользователей: {len(users)}")

        # 3. Get all active sources
        print("\n3. Получение активных источников...")
        select_sources_stmt = select(Source).where(Source.is_active)
        sources_result = await session.execute(select_sources_stmt)
        sources = sources_result.scalars().all()
        print(f"   Найдено источников: {len(sources)}")

        # 4. Create subscriptions for each user-source pair
        print("\n4. Создание подписок...")
        created = 0
        for user in users:
            for source in sources:
                # Check if subscription already exists
                select_sub_stmt = select(Subscription).where(
                    Subscription.user_fk == user.id, Subscription.source_fk == source.id
                )
                sub_result = await session.execute(select_sub_stmt)
                if sub_result.scalar_one_or_none():
                    continue

                # Create subscription
                sub = Subscription(user_fk=user.id, source_fk=source.id)
                session.add(sub)
                created += 1
                print(f"   ✅ {user.user_id} -> {source.username or source.title}")

        await session.flush()
        print(f"\n   Создано подписок: {created}")

    print("\n✅ Миграция завершена!")


if __name__ == "__main__":
    asyncio.run(migrate())
