import os
import sys

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.logger import logger, setup_logging
from ml.scoring import AdScorer, MemeScorer


def test_iphone_giveaway_promo() -> None:
    """
    Тест рекламного текста розыгрыша iPhone.
    Проверяет скоринг в двух сценариях:
    1. Прямое сообщение в бота (без source_username)
    2. Сообщение из канала (с source_username)
    """

    logger.info("=" * 80)
    logger.info("ТЕСТ: Розыгрыш iPhone/PlayStation/Dyson")
    logger.info("=" * 80)

    # Тестируемый текст
    test_text = """**СУТКИ** до полного джингл беллс — да, через часа мы объявим результаты **РОЗЫГРЫША**.

У вас еще есть время поучаствовать и выиграть **iPhone 17 Pro Max 256 GB**, **PlayStation 5 Slim Digital** или **фен Dyson Supersonic**.

**ТРИ ПРОСТЫХ действия:**

• Подписаться на [Бэкдор.](https://t.me/whackdoor)
• Подписаться на [iPoint.](https://t.me/+OaV6eWOpk3EyZWFi)
• Прожать "**УЧАСТВОВАТЬ**" под [этим постом.](https://t.me/whackdoor/24392)

Еще раз: **22 декабря, 12:00** — подводим **ИТОГИ**! Успевайте."""

    logger.info("\nИСХОДНЫЙ ТЕКСТ:")
    logger.info("-" * 40)
    logger.info(test_text)
    logger.info("-" * 40)

    scorer = AdScorer()
    meme_scorer = MemeScorer()

    # ============================================
    # СЦЕНАРИЙ 1: Прямое сообщение в бота
    # ============================================
    logger.info("\n" + "=" * 80)
    logger.info("СЦЕНАРИЙ 1: Прямое сообщение в бота (без source_username)")
    logger.info("=" * 80)

    result_direct = scorer.score(test_text, source_username=None)
    meme_result = meme_scorer.score(test_text, has_image=False, photo_count=0)

    logger.info("\nДЕТАЛЬНЫЙ АНАЛИЗ AdScorer:")
    logger.info(f"   keywords:    {result_direct.component_scores['keywords']:.2f}")
    logger.info(f"   patterns:    {result_direct.component_scores['patterns']:.2f}")
    logger.info(f"   emoji_ratio: {result_direct.component_scores['emoji_ratio']:.2f}")
    logger.info(f"   caps_ratio:  {result_direct.component_scores['caps_ratio']:.2f}")

    logger.info("\nИТОГОВЫЙ СКОРИНГ:")
    logger.info(f"   Ad Score:   {result_direct.total_score:.2f}")
    logger.info(f"   Meme Score: {meme_result.total_score:.2f}")
    logger.info(f"   Verdict:    {result_direct.verdict}")

    logger.info("\nСИГНАЛЫ Ad:")
    for signal in result_direct.reasons:
        logger.info(f"   • {signal}")

    logger.info("\nСИГНАЛЫ Meme:")
    for signal in meme_result.reasons:
        logger.info(f"   • {signal}")

    # Info block как в боте
    def _fmt_signals(signals: list[str]) -> str:
        return ", ".join(signals) if signals else "—"

    ad_signals = _fmt_signals(result_direct.reasons)
    meme_signals = _fmt_signals(meme_result.reasons)

    logger.info("\nИНФО-БЛОК (как в чате бота):")
    chat_block = (
        "Анализ контента\n\n"
        f"Ad Score: {result_direct.total_score:.2f} (сигналы: {ad_signals})\n"
        f"Meme Score: {meme_result.total_score:.2f} (сигналы: {meme_signals})\n"
        f"Тип: {result_direct.verdict.title()}\n"
    )
    logger.info(chat_block)

    # ============================================
    # СЦЕНАРИЙ 2: Сообщение из канала
    # ============================================
    logger.info("\n" + "=" * 80)
    logger.info("СЦЕНАРИЙ 2: Сообщение из канала (source_username='whackdoor')")
    logger.info("=" * 80)

    result_channel = scorer.score(test_text, source_username="whackdoor")

    logger.info("\nДЕТАЛЬНЫЙ АНАЛИЗ AdScorer:")
    logger.info(f"   keywords:    {result_channel.component_scores['keywords']:.2f}")
    logger.info(f"   patterns:    {result_channel.component_scores['patterns']:.2f}")
    logger.info(f"   emoji_ratio: {result_channel.component_scores['emoji_ratio']:.2f}")
    logger.info(f"   caps_ratio:  {result_channel.component_scores['caps_ratio']:.2f}")

    logger.info("\nИТОГОВЫЙ СКОРИНГ:")
    logger.info(f"   Ad Score:   {result_channel.total_score:.2f}")
    logger.info(f"   Meme Score: {meme_result.total_score:.2f}")
    logger.info(f"   Verdict:    {result_channel.verdict}")

    logger.info("\nСИГНАЛЫ Ad:")
    for signal in result_channel.reasons:
        logger.info(f"   • {signal}")

    ad_signals_channel = _fmt_signals(result_channel.reasons)

    logger.info("\nИНФО-БЛОК (как в канале):")
    channel_block = (
        "---\n"
        f"Ad: {result_channel.total_score:.2f} | Meme: {meme_result.total_score:.2f}\n"
        f"Type: {result_channel.verdict.title()} | Match: —\n"
        f"Signals — Ad: {ad_signals_channel} | Meme: {meme_signals}\n"
    )
    logger.info(channel_block)

    # ============================================
    # АНАЛИЗ ПРОБЛЕМЫ
    # ============================================
    logger.info("\n" + "=" * 80)
    logger.info("АНАЛИЗ: Почему пост не определяется как реклама?")
    logger.info("=" * 80)

    # Проверяем какие ключевые слова НЕ срабатывают
    text_lower = test_text.lower()

    logger.info("\nПроверка ключевых слов:")

    logger.info("\n   STRONG (вес 0.8):")
    strong_found = []
    for kw in sorted(scorer.KEYWORDS_STRONG):
        if kw:  # Skip empty string
            found = kw in text_lower
            status = "ДА" if found else "НЕТ"
            if found:
                strong_found.append(kw)
                logger.info(f"      {status} '{kw}'")

    logger.info("\n   MEDIUM (вес 0.4):")
    medium_found = []
    for kw in sorted(scorer.KEYWORDS_MEDIUM):
        found = kw in text_lower
        status = "ДА" if found else "НЕТ"
        if found:
            medium_found.append(kw)
            logger.info(f"      {status} '{kw}'")

    logger.info("\n   WEAK (вес 0.2):")
    weak_found = []
    for kw in sorted(scorer.KEYWORDS_WEAK):
        found = kw in text_lower
        status = "ДА" if found else "НЕТ"
        if found:
            weak_found.append(kw)
            logger.info(f"      {status} '{kw}'")

    logger.info("\nПроверка паттернов:")
    for name, pattern in scorer.AD_PATTERNS.items():
        matches = pattern.findall(test_text)
        if matches:
            logger.info(f"   ДА {name}: {len(matches)} совпадений")
        else:
            logger.info(f"   НЕТ {name}")

    # Рекомендации
    logger.info("\n" + "=" * 80)
    logger.info("РЕКОМЕНДАЦИИ ПО УЛУЧШЕНИЮ ДЕТЕКЦИИ")
    logger.info("=" * 80)

    recommendations = []

    # Проверяем что НЕ триггерится
    if "розыгрыш" not in text_lower or "розыгрыш" not in scorer.KEYWORDS_MEDIUM:
        recommendations.append("• Добавить 'розыгрыш' в KEYWORDS_MEDIUM")

    if not any(kw in text_lower for kw in ["iphone", "playstation", "dyson"]):
        recommendations.append("• Добавить 'iphone', 'playstation', 'dyson' в списки")

    if "участвовать" not in text_lower or "участвовать" not in scorer.KEYWORDS_WEAK:
        recommendations.append("• Добавить 'участвовать' в KEYWORDS_WEAK")

    if "подписаться" not in text_lower or "подписаться" not in scorer.KEYWORDS_WEAK:
        recommendations.append("• Добавить 'подписаться' в KEYWORDS_WEAK")

    if "успевайте" in text_lower and "успевайте" not in scorer.KEYWORDS_WEAK:
        recommendations.append("• 'успевайте' уже в KEYWORDS_WEAK ✓")

    if "выиграть" not in text_lower or "выиграть" not in scorer.KEYWORDS_WEAK:
        recommendations.append("• Добавить 'выиграть' в KEYWORDS_WEAK")

    for rec in recommendations:
        logger.info(rec)

    logger.info("\n[ТЕСТ ЗАВЕРШЕН]")
    assert 0 <= result_channel.total_score <= result_direct.total_score <= 1


if __name__ == "__main__":
    # Setup logging for test output
    setup_logging()

    logger.info("Starting test_iphone_giveaway_promo...")
    test_iphone_giveaway_promo()
    logger.info("Test completed.")
