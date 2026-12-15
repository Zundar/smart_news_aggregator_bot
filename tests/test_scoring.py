import math
import os
import sys

import pytest

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.config import config
from core.logger import logger, setup_logging
from ml.scoring import AdScorer


def test_hard_promo() -> None:
    logger.info("Testing Hard Promo (erid/tag)...")
    scorer = AdScorer()

    # erid boost
    text1 = "Продам гараж erid: 12345"
    result1 = scorer.score(text1)
    logger.info(f"Text: {text1}, Score: {result1.total_score}, Verdict: {result1.verdict}")
    assert result1.total_score >= 0.8

    # #намприслали tag
    text2 = "#намприслали На WB был найден лучший подарок"
    result2 = scorer.score(text2)
    logger.info(
        f"Text: {text2}, Score: {result2.total_score}, Verdict: {result2.verdict}, Reasons: {result2.reasons}"
    )
    # #намприслали is now KEYWORDS_STRONG (0.8)
    # score_base = 0.25 * 0.8 + ... = 0.2
    # but it's a strong keyword, let's see logic.
    # AdScorer does NOT have separate boost for strong keywords anymore, only for legal markers.
    # Ah, I added #намприслали to KEYWORDS_STRONG.
    # 0.8 * 0.25 (weight) = 0.2
    # WB is KEYWORDS_MEDIUM (0.4) -> 0.4 * 0.25 = 0.1
    # Total Ad = 0.3. Still low if no patterns/links.
    # The user screenshot showed Ad: 0.000 because it was MISSING from keywords.
    assert result2.total_score > 0.1
    logger.info("[PASSED]")


def test_keyword_weighted_sum() -> None:
    logger.info("Testing Keyword Weighted Sum...")
    scorer = AdScorer()
    # 2 strong keywords: казино, букмекер
    # 1 medium: скидка
    # 1 weak: жми
    # score = 0.8*2 + 0.4*1 + 0.2*1 = 1.6 + 0.4 + 0.2 = 2.2 -> capped at 1.0
    text = "Казино и букмекер предлагают скидку! Жми скорее."
    result = scorer.score(text)
    logger.info(
        f"Text: {text}, Score: {result.total_score}, Verdict: {result.verdict}, Reasons: {result.reasons}"
    )

    kw_score = result.component_scores["keywords"]
    logger.info(f"Keyword Score: {kw_score}")
    assert kw_score >= 1.0
    logger.info("[PASSED]")


def test_pattern_count_scoring() -> None:
    logger.info("Testing Pattern Count Scoring...")
    scorer = AdScorer()
    unit = (
        config.ad_detection.scorer.weights.w1
        + (1 - math.exp(-0.5)) * config.ad_detection.scorer.weights.w2
    )
    pattern_weights = config.ad_detection.scorer.pattern_weights.model_dump()
    # 1 pattern: url
    text1 = "Check this: https://example.com"
    r1 = scorer.score(text1)
    logger.info(f"1 pattern score: {r1.component_scores['patterns']}")
    assert r1.component_scores["patterns"] == pytest.approx(unit * pattern_weights["url"])

    # 2 patterns: url + emoji_spam
    # Using real emojis for pattern match, but not printing them
    text2_real = "Check this: 🔥🔥 https://example.com"
    r2_real = scorer.score(text2_real)
    logger.info(f"2 patterns score: {r2_real.component_scores['patterns']}")
    assert r2_real.component_scores["patterns"] == pytest.approx(
        unit * (pattern_weights["url"] + pattern_weights["emoji_spam"])
    )

    # 3 patterns: url + emoji_spam + discount
    text3 = "Sale 50% off! 🔥🔥🔥 https://example.com"
    r3 = scorer.score(text3)
    logger.info(f"3 patterns score: {r3.component_scores['patterns']}")
    assert r3.component_scores["patterns"] == pytest.approx(
        unit
        * (
            pattern_weights["url"]
            + pattern_weights["emoji_spam"]
            + pattern_weights["discount_pattern"]
        )
    )
    assert scorer.score("Plain neutral text").component_scores["patterns"] == 0
    logger.info("[PASSED]")


def test_links_contribute_to_patterns() -> None:
    scorer = AdScorer()
    one = scorer.score("Short text https://example.com/1")
    two = scorer.score("Short text https://example.com/1 https://example.com/2")
    assert 0 < one.component_scores["patterns"] < two.component_scores["patterns"]
    assert two.details is not None
    assert two.details["links"] == ["https://example.com/1", "https://example.com/2"]


def test_cta_link_boost(monkeypatch: pytest.MonkeyPatch) -> None:
    logger.info("Testing CTA + Link Boost...")
    scorer = AdScorer()
    # CTA (подпишись на наш канал) + Link
    text = "Подпишись на наш канал https://t.me/channel"
    monkeypatch.setattr(config.ad_detection.scorer.boosts, "cta_link", 0.15)
    r = scorer.score(text)
    logger.info(f"Score: {r.total_score}, Reasons: {r.reasons}")
    assert "cta_link_boost" in r.reasons
    monkeypatch.setattr(config.ad_detection.scorer.boosts, "cta_link", 0.0)
    without_boost = scorer.score(text)
    assert r.total_score - without_boost.total_score == pytest.approx(0.15, abs=0.01)
    logger.info("[PASSED]")


def test_alfa_bank_post_patterns() -> None:
    logger.info("Testing Alfa-Bank post patterns and scoring...")
    scorer = AdScorer()
    text = (
        "Приложение Альфа-Банка признано ЛУЧШИМ в стране — по мнению независимых экспертов Markswebb. "
        "Стабильность — признак мастерства. Седьмой год подряд получаем награды в номинациях "
        "«Лучший цифровой банк для повседневных операций» и «Лучший цифровой офис». "
        "Теперь в приложении есть сторис, сканер квитанций https://t.me/AlfaBank/2875 "
        "и разделы https://t.me/AlfaBank/2746 Дом, Авто, Счета на оплату, Мои платежи. "
        "А ещё самый харизматичный персонаж в мировом финтехе — Пуш https://t.me/AlfaBank/3249."
    )
    r = scorer.score(text)
    logger.info(f"Score: {r.total_score}, Reasons: {r.reasons}, Components: {r.component_scores}")
    # Expect bank_pattern to trigger on Альфа-Банка, and links/telegram_link/high density patterns
    assert any("bank_pattern" in reason for reason in r.reasons)
    assert r.details is not None and r.details["links"]
    assert r.total_score >= 0.5  # should classify as promo-ish

    # Info blocks (as displayed in bot flows)
    # 1) Direct chat analysis handler
    def _fmt_signals(signals: list[str]) -> str:
        return ", ".join(signals) if signals else "—"

    ad_signals = _fmt_signals(r.reasons)
    meme_signals = _fmt_signals([])
    chat_block = (
        "🔍 Анализ контента\n\n"
        f"📊 Ad Score: {r.total_score:.2f} (сигналы: {ad_signals})\n"
        f"🎭 Meme Score: 0.00 (сигналы: {meme_signals})\n"
        f"📄 Тип: Promo\n"
        f"🚦 Вердикт: Promo ⚠️\n"
    )
    logger.info("[Chat flow block]\n" + chat_block)

    # 2) Channel notification block
    channel_block = (
        "---\n"
        f"📊 Ad: {r.total_score:.2f} | 🎭 Meme: 0.00\n"
        f"📄 Type: Promo | ⭐ Match: —\n"
        f"🧠 Signals — Ad: {ad_signals} | Meme: {meme_signals}\n"
    )
    logger.info("[Channel flow block]\n" + channel_block)

    logger.info("[PASSED]")


def test_iphone_giveaway_promo() -> None:
    """
    Тест рекламного текста розыгрыша iPhone.
    Проверяет скоринг в двух сценариях:
    1. Прямое сообщение в бота (без source_username)
    2. Сообщение из канала (с source_username)
    """
    from ml.scoring import MemeScorer

    logger.info("\n" + "=" * 80)
    logger.info("ТЕСТ: Розыгрыш iPhone/PlayStation/Dyson")
    logger.info("=" * 80)

    # Тестируемый текст
    test_text = """**CУТКИ** до полного джингл беллс — да, через часа мы объявим результаты **РОЗЫГРЫША**.

У вас еще есть время поучаствовать и выиграть **iPhone 17 Pro Max 256 GB**, **PlayStation 5 Slim Digital** или **фен Dyson Supersonic**.

**ТРИ ПРОСТЫХ действия:**

• Подписаться на [Бэкдор.](https://t.me/whackdoor)
• Подписаться на [iPoint.](https://t.me/+OaV6eWOpk3EyZWFi)
• Прожать «**УЧАСТВОВАТЬ**» под [этим постом.](https://t.me/whackdoor/24392)

Еще раз: **22 декабря, 12:00** — подводим **ИТОГИ**! Успевайте."""

    logger.info("📝 ИСХОДНЫЙ ТЕКСТ:")
    logger.info("-" * 40)
    logger.info(test_text)
    logger.info("-" * 40)

    scorer = AdScorer()
    meme_scorer = MemeScorer()

    # ============================================
    # СЦЕНАРИЙ 1: Прямое сообщение в бота
    # ============================================
    logger.info("" + "=" * 80)
    logger.info("📱 СЦЕНАРИЙ 1: Прямое сообщение в бота (без source_username)")
    logger.info("=" * 80)

    result_direct = scorer.score(test_text, source_username=None)
    meme_result = meme_scorer.score(test_text, has_image=False, photo_count=0)

    logger.info("🔍 ДЕТАЛЬНЫЙ АНАЛИЗ AdScorer:")
    logger.info(f"   ├── keywords:    {result_direct.component_scores['keywords']:.2f}")
    logger.info(f"   ├── patterns:    {result_direct.component_scores['patterns']:.2f}")
    logger.info(f"   ├── emoji_ratio: {result_direct.component_scores['emoji_ratio']:.2f}")
    logger.info(f"   └── caps:        {result_direct.component_scores['caps_ratio']:.2f}")

    logger.info("📊 ИТОГОВЫЙ СКОРИНГ:")
    logger.info(f"   ├── Ad Score:   {result_direct.total_score:.2f}")
    logger.info(f"   ├── Meme Score: {meme_result.total_score:.2f}")
    logger.info(f"   └── Verdict:    {result_direct.verdict}")

    logger.info("🚨 СИГНАЛЫ Ad:")
    for signal in result_direct.reasons:
        logger.info(f"   • {signal}")

    logger.info("🎭 СИГНАЛЫ Meme:")
    for signal in meme_result.reasons:
        logger.info(f"   • {signal}")

    # Info block как в боте
    def _fmt_signals(signals: list[str]) -> str:
        return ", ".join(signals) if signals else "—"

    ad_signals = _fmt_signals(result_direct.reasons)
    meme_signals = _fmt_signals(meme_result.reasons)

    logger.info("📋 ИНФО-БЛОК (как в чате бота):")
    chat_block = (
        "🔍 Анализ контента\n\n"
        f"📊 Ad Score: {result_direct.total_score:.2f} (сигналы: {ad_signals})\n"
        f"🎭 Meme Score: {meme_result.total_score:.2f} (сигналы: {meme_signals})\n"
        f"📄 Тип: {result_direct.verdict.title()}\n"
    )
    logger.info(chat_block)

    # ============================================
    # СЦЕНАРИЙ 2: Сообщение из канала
    # ============================================
    logger.info("" + "=" * 80)
    logger.info("📺 СЦЕНАРИЙ 2: Сообщение из канала (source_username='whackdoor')")
    logger.info("=" * 80)

    result_channel = scorer.score(test_text, source_username="whackdoor")

    logger.info("🔍 ДЕТАЛЬНЫЙ АНАЛИЗ AdScorer:")
    logger.info(f"   ├── keywords:    {result_channel.component_scores['keywords']:.2f}")
    logger.info(f"   ├── patterns:    {result_channel.component_scores['patterns']:.2f}")
    logger.info(f"   ├── emoji_ratio: {result_channel.component_scores['emoji_ratio']:.2f}")
    logger.info(f"   └── caps:        {result_channel.component_scores['caps_ratio']:.2f}")

    logger.info("📊 ИТОГОВЫЙ СКОРИНГ:")
    logger.info(f"   ├── Ad Score:   {result_channel.total_score:.2f}")
    logger.info(f"   ├── Meme Score: {meme_result.total_score:.2f}")
    logger.info(f"   └── Verdict:    {result_channel.verdict}")

    logger.info("🚨 СИГНАЛЫ Ad:")
    for signal in result_channel.reasons:
        logger.info(f"   • {signal}")

    ad_signals_channel = _fmt_signals(result_channel.reasons)

    logger.info("📋 ИНФО-БЛОК (как в канале):")
    channel_block = (
        "---\n"
        f"📊 Ad: {result_channel.total_score:.2f} | 🎭 Meme: {meme_result.total_score:.2f}\n"
        f"📄 Type: {result_channel.verdict.title()} | ⭐ Match: —\n"
        f"🧠 Signals — Ad: {ad_signals_channel} | Meme: {meme_signals}\n"
    )
    logger.info(channel_block)

    # ============================================
    # АНАЛИЗ ПРОБЛЕМЫ
    # ============================================
    logger.info("" + "=" * 80)
    logger.info("🔬 АНАЛИЗ: Почему пост не определяется как реклама?")
    logger.info("=" * 80)

    # Проверяем какие ключевые слова НЕ срабатывают
    text_lower = test_text.lower()

    logger.info("🔍 Проверка ключевых слов:")

    logger.info("   STRONG (вес 0.8):")
    for kw in sorted(scorer.KEYWORDS_STRONG):
        if kw:  # Skip empty string
            found = kw in text_lower
            status = "✅" if found else "❌"
            logger.info(f"      {status} '{kw}'")

    logger.info("   MEDIUM (вес 0.4):")
    for kw in sorted(scorer.KEYWORDS_MEDIUM):
        found = kw in text_lower
        status = "✅" if found else "❌"
        if found:
            logger.info(f"      {status} '{kw}'")

    logger.info("   WEAK (вес 0.2):")
    for kw in sorted(scorer.KEYWORDS_WEAK):
        found = kw in text_lower
        status = "✅" if found else "❌"
        if found:
            logger.info(f"      {status} '{kw}'")

    logger.info("🔍 Проверка паттернов:")
    for name, pattern in scorer.AD_PATTERNS.items():
        matches = pattern.findall(test_text)
        if matches:
            logger.info(f"   ✅ {name}: {matches[:3]}...")
        else:
            logger.info(f"   ❌ {name}")

    # Рекомендации
    logger.info("" + "=" * 80)
    logger.info("💡 РЕКОМЕНДАЦИИ ПО УЛУЧШЕНИЮ ДЕТЕКЦИИ")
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

    if "успей" in text_lower and "успей" not in scorer.KEYWORDS_WEAK:
        recommendations.append("• 'успей' уже в KEYWORDS_WEAK ✓")

    if "выиграть" not in text_lower or "выиграть" not in scorer.KEYWORDS_WEAK:
        recommendations.append("• Добавить 'выиграть' в KEYWORDS_WEAK")

    for rec in recommendations:
        logger.info(rec)

    logger.info("[TEST COMPLETED]")
    assert 0 <= result_channel.total_score <= result_direct.total_score <= 1


def test_game_of_thrones_leak() -> None:
    logger.info("Testing Game of Thrones leak text...")
    scorer = AdScorer()

    text = (
        'В сеть слили новый сериал по Игре престолов. <a href="https://t.me/whackdoor">Бэкдор</a>'
    )
    result = scorer.score(text)
    logger.info(f"Text: {text}")
    logger.info(f"Score: {result.total_score}, Verdict: {result.verdict}")
    logger.info(f"Reasons: {result.reasons}")
    logger.info(f"Component scores: {result.component_scores}")

    # This should have medium score due to the link
    # Has URL and telegram_link patterns, but no keywords or CTA
    assert result.total_score < 0.6, f"Expected medium score due to link, got {result.total_score}"
    assert result.verdict == "not promo", f"Expected 'not promo', got '{result.verdict}'"
    logger.info("[PASSED] Game of Thrones leak with link correctly identified as non-promo")


if __name__ == "__main__":
    # Setup logging for test output
    setup_logging()

    try:
        test_hard_promo()
        test_keyword_weighted_sum()
        test_pattern_count_scoring()
        test_links_contribute_to_patterns()
        with pytest.MonkeyPatch.context() as monkeypatch:
            test_cta_link_boost(monkeypatch)
        test_alfa_bank_post_patterns()
        test_iphone_giveaway_promo()
        test_game_of_thrones_leak()
        logger.info("All tests passed successfully!")
    except AssertionError:
        logger.error("[FAILED] Test failed!")
        sys.exit(1)
