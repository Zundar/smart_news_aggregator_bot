"""
Replay specified posts through delivery service without rewinding RSS offsets.
"""

import asyncio
from datetime import UTC, datetime

from aiogram import Bot
from sqlalchemy import select

from bot.logic import set_aiogram_bot
from core.config import config
from database.models import Message
from database.session import get_session
from services.ingestion_schemas import Media, RawPost
from services.post_delivery import PostDeliveryService


async def replay_posts(post_ids: list[int]) -> None:
    bot_token = config.telegram.bot_token.get_secret_value()
    if not bot_token:
        print("[ERROR] BOT_TOKEN not configured", flush=True)
        return

    print(f"[INFO] Initializing bot and delivery service for {len(post_ids)} posts...", flush=True)
    bot = Bot(token=bot_token)
    set_aiogram_bot(bot)

    delivery = PostDeliveryService()

    try:
        async with get_session() as session:
            stmt = (
                select(Message)
                .where(Message.message_id.in_(post_ids))
                .order_by(Message.message_id.asc())
            )
            result = await session.execute(stmt)
            messages = list(result.scalars().all())

        print(f"[INFO] Loaded {len(messages)} messages from database", flush=True)

        for idx, m in enumerate(messages, 1):
            extra = dict(m.extra_data) if m.extra_data else {}

            # Clear false semantic duplicate marker if present
            if extra.get("semantic_duplicate"):
                extra["semantic_duplicate"] = False
                async with get_session() as session:
                    db_m = await session.get(Message, m.id)
                    if db_m:
                        db_m.extra_data = extra
                        await session.commit()
                m.extra_data = extra

            media_list = []
            if "media" in extra and isinstance(extra["media"], list):
                for item in extra["media"]:
                    if isinstance(item, dict) and "type" in item and "url" in item:
                        media_list.append(Media(type=item["type"], url=item["url"]))

            pub_str = extra.get("published_at")
            pub_dt = datetime.fromisoformat(pub_str) if pub_str else datetime.now(UTC)

            channel_username = extra.get("channel_username", "samshit_watchers")
            post_url = extra.get("url", f"https://t.me/{channel_username}/{m.message_id}")

            raw_post = RawPost(
                source="telegram",
                channel=channel_username,
                post_id=str(m.message_id),
                url=post_url,
                text=m.content or "",
                media=media_list,
                published_at=pub_dt,
                event_type="post",
            )

            source_id = m.source_fk or 1

            print(
                f"[{idx}/{len(messages)}] Replaying post {m.message_id} (db_id={m.id}, spam_score={m.spam_score:.2f}, media={len(media_list)})...",
                flush=True,
            )
            try:
                await delivery.deliver_post(raw_post, source_id=source_id, message_db_id=m.id)
                print(
                    f"[{idx}/{len(messages)}] Post {m.message_id} processed successfully",
                    flush=True,
                )
            except Exception as e:
                print(f"[{idx}/{len(messages)}] Post {m.message_id} failed: {e}", flush=True)

            await asyncio.sleep(1.5)

        print("[OK] Replay completed successfully", flush=True)

    finally:
        await bot.session.close()
        await delivery.close()


if __name__ == "__main__":
    target_ids = [22227, 22228, 22229, 22230, 22232, 22235, 22236, 22238, 22239, 22240, 22243]
    asyncio.run(replay_posts(target_ids))
