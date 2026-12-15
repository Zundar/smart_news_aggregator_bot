"""
Main orchestrator for Smart News Aggregator Bot.

Responsibilities:
Manages lifecycle of:
1. Initialize Bot (aiogram) and RSS Polling Service
2. Run both concurrently via asyncio.gather
3. Handle graceful shutdown on SIGTERM/SIGINT

Usage:
    python main.py
    # or
    uv run python main.py
"""

import asyncio
import signal
import sys
from typing import TYPE_CHECKING, Any

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.enums import ParseMode
from aiogram.utils.backoff import BackoffConfig

from core.config import config
from core.logger import logger, setup_logging
from database.session import dispose_engine, init_db

if TYPE_CHECKING:
    from services.rss_polling import RSSPollingService


class Application:
    """
    Main application orchestrator.

    Manages lifecycle of:
    - Telegram Bot (aiogram)
    - RSS Polling Service
    - Database connections
    - Graceful shutdown
    """

    def __init__(self) -> None:
        """Initialize application components."""
        self.bot: Bot | None = None
        self.dp: Dispatcher | None = None
        self.rss_polling_service: RSSPollingService | None = None
        self._shutdown_event = asyncio.Event()
        self._tasks: list[asyncio.Task[Any]] = []

    def setup_bot(self) -> tuple[Bot, Dispatcher]:
        """
        Initialize aiogram Bot and Dispatcher.

        Returns:
            Tuple of (Bot, Dispatcher)
        """
        logger.info("Initializing Telegram Bot...")

        # Increase HTTP timeout to reduce TelegramNetworkError: timeout
        session = AiohttpSession(timeout=30)
        bot = Bot(
            token=config.telegram.bot_token.get_secret_value(),
            default=DefaultBotProperties(parse_mode=ParseMode.HTML),
            session=session,
        )

        dp = Dispatcher()

        # Register routers
        from bot.handlers import router

        dp.include_router(router)

        # Set bot commands menu
        async def set_commands() -> None:
            from aiogram.types import BotCommand

            commands = [
                BotCommand(command="start", description="Начать работу"),
                BotCommand(command="help", description="Справка"),
                BotCommand(command="subscribe", description="Добавить источник"),
                BotCommand(command="unsubscribe", description="Удалить источник"),
                BotCommand(command="feed", description="Лента новостей"),
                BotCommand(command="sources", description="Список источников"),
                BotCommand(command="profile", description="Мой профиль"),
                BotCommand(command="stats", description="Статистика"),
            ]
            await bot.set_my_commands(commands)
            logger.info("Bot commands menu set")

        # Schedule commands setup
        dp.startup.register(set_commands)

        logger.info("Bot initialized")
        return bot, dp

    def setup_rss_polling(self) -> None:
        """Initialize RSS polling service."""
        from services.rss_polling import RSSPollingService

        logger.info("Initializing RSS polling service...")

        # Inject aiogram bot for notifications
        if self.bot:
            from bot.logic import set_aiogram_bot

            set_aiogram_bot(self.bot)

        service = RSSPollingService()
        self.rss_polling_service = service

        # Register in global state for access from handlers
        from bot.state import set_rss_polling_service

        set_rss_polling_service(service)

        logger.info("RSS polling service initialized")

    async def start_bot(self) -> None:
        """Start aiogram bot polling."""
        if not self.bot or not self.dp:
            return

        logger.info("Starting Bot polling...")
        try:
            await self.dp.start_polling(
                self.bot,
                polling_timeout=30,
                backoff_config=BackoffConfig(
                    min_delay=1.0,
                    max_delay=30.0,
                    factor=2.0,
                    jitter=0.2,
                ),
                allowed_updates=self.dp.resolve_used_update_types(),
            )
        except asyncio.CancelledError:
            logger.info("Bot polling cancelled")

    async def start_rss_polling(self) -> None:
        """Start RSS polling service."""
        if not self.rss_polling_service:
            return

        logger.info("Starting RSS polling...")
        try:
            await self.rss_polling_service.start_polling()
            logger.info("RSS polling started, waiting for shutdown...")

            # Keep running until shutdown (check periodically for cancellation)
            while not self._shutdown_event.is_set():
                try:
                    await asyncio.wait_for(self._shutdown_event.wait(), timeout=1.0)
                except TimeoutError:
                    continue  # Keep waiting
        except asyncio.CancelledError:
            logger.info("RSS polling task cancelled")
        except Exception as e:
            logger.error("RSS polling error", error=str(e))

    async def shutdown(self) -> None:
        """
        Graceful shutdown procedure.

        Order:
        1. Stop RSS polling
        2. Stop bot polling
        3. Dispose database engine
        """
        logger.info("Initiating graceful shutdown...")

        # 1. Stop RSS polling
        if hasattr(self, "rss_polling_service") and self.rss_polling_service:
            logger.debug("Stopping RSS polling...")
            try:
                await asyncio.wait_for(self.rss_polling_service.stop_polling(), timeout=5.0)
                await asyncio.wait_for(self.rss_polling_service.close(), timeout=5.0)
                logger.debug("RSS polling stopped")
            except Exception as e:
                logger.warning("RSS polling stop error", error=str(e))

        # 2. Stop bot polling
        if hasattr(self, "dp") and self.dp:
            logger.debug("Stopping bot polling...")
            try:
                await asyncio.wait_for(self.dp.stop_polling(), timeout=5.0)
                logger.debug("Bot polling stopped")
            except Exception as e:
                logger.warning("Bot polling stop error", error=str(e))

        # 3. Close bot session
        if hasattr(self, "bot") and self.bot:
            logger.debug("Closing bot session...")
            try:
                await asyncio.wait_for(self.bot.session.close(), timeout=2.0)
                logger.debug("Bot session closed")
            except Exception as e:
                logger.warning("Bot session close error", error=str(e))

        # 4. Dispose database connections
        logger.debug("Disposing database engine...")
        try:
            await asyncio.wait_for(dispose_engine(), timeout=2.0)
            logger.debug("Database engine disposed")
        except Exception as e:
            logger.warning("Database dispose error", error=str(e))

        logger.info("Shutdown complete")

    def setup_signal_handlers(self, loop: asyncio.AbstractEventLoop) -> None:
        """
        Setup signal handlers for graceful shutdown.

        Args:
            loop: Event loop to register handlers with
        """
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:

                def _make_handler(signal_value: signal.Signals) -> None:
                    asyncio.create_task(self._handle_signal(signal_value))

                loop.add_signal_handler(sig, _make_handler, sig)
                logger.debug(f"Signal handler registered for {sig.name}")
            except NotImplementedError:
                # Windows doesn't support add_signal_handler
                logger.debug(f"Signal handler not supported for {sig.name} on this platform")

    async def _handle_signal(self, sig: signal.Signals) -> None:
        """Handle shutdown signal."""
        logger.info(f"Received signal {sig.name}, shutting down...")
        await self.shutdown()

    async def run(self) -> None:
        """
        Main application entry point.

        Orchestrates startup, concurrent execution, and shutdown.
        """
        # Setup logging first
        setup_logging(
            log_level=config.app.log_level,
            file_log_level=config.app.log_file_level,
            logs_dir=config.app.logs_dir,
            rotation=config.app.log_rotation,
        )

        logger.info("=" * 50)
        logger.info("Smart News Aggregator Bot - Starting")
        logger.info("=" * 50)

        # Initialize database
        try:
            await init_db()
        except Exception as e:
            logger.error("Database initialization failed", error=str(e))
            sys.exit(1)

        # Setup components
        self.bot, self.dp = self.setup_bot()
        self.setup_rss_polling()

        # Setup signal handlers
        loop = asyncio.get_running_loop()
        self.setup_signal_handlers(loop)

        # Run both clients concurrently
        logger.info("Starting services...")

        # Create tasks
        bot_task = asyncio.create_task(self.start_bot())
        rss_task = asyncio.create_task(self.start_rss_polling())
        self._tasks = [bot_task, rss_task]

        try:
            # Wait for any task to complete (or be cancelled)
            done, pending = await asyncio.wait(
                self._tasks,
                return_when=asyncio.FIRST_EXCEPTION,
            )

            # Check for exceptions
            for task in done:
                if task.exception():
                    logger.error("Task failed", error=str(task.exception()))

        except asyncio.CancelledError:
            logger.info("Tasks cancelled")
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received")
        except Exception as e:
            logger.error("Service error", error=str(e))
        finally:
            # Cancel pending tasks
            for task in self._tasks:
                if not task.done():
                    task.cancel()

            # Wait for tasks to be cancelled
            if self._tasks:
                await asyncio.gather(*self._tasks, return_exceptions=True)

            await self.shutdown()


def main() -> None:
    """Entry point."""
    app = Application()

    try:
        asyncio.run(app.run())
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        # Force exit on Windows
        sys.exit(0)
    except Exception as e:
        logger.exception("Fatal error", error=str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
