import os
import sys

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.logger import logger, setup_logging
from ml.scoring import AdScorer


def test_bank_pattern_cases() -> None:
    """
    Тест нового паттерна банков с падежными окончаниями
    """
    logger.info("=" * 80)
    logger.info("ТЕСТ: Новый паттерн банков с падежными окончаниями")
    logger.info("=" * 80)

    scorer = AdScorer()

    test_cases = [
        # Базовые случаи (должны совпадать)
        ("Кредит в Сбербанке", "Сбербанк"),
        ("Инвестиции в Сбере", "Сбер"),
        ("Займ в ВТБ", "ВТБ"),
        # Падежные окончания (должны совпадать с новым паттерном)
        ("Кредит от Сбера", "Сбер + а"),
        ("Информация о Сберу", "Сбер + у"),
        ("Работа со Сбером", "Сбер + ом"),
        ("Вклады в Сбере", "Сбер + е"),
        ("Услуги Сберы", "Сбер + ы"),
        ("Филиалы Сберов", "Сбер + ов"),
        ("Кредиты Сберам", "Сбер + ам"),
        ("Заявки Сберами", "Сбер + ами"),
        # НЕ должны совпадать (проверка на ложные срабатывания)
        ("Сберкасса", "Нет совпадения"),
        ("Сбертехнологии", "Нет совпадения"),
        ("Сбербанктех", "Нет совпадения"),
        ("ВТБшка", "Нет совпадения"),
        ("Сберкоманда", "Нет совпадения"),
        # Реальные названия банков
        ("Кредит в Альфа-Банке", "Альфа-Банк"),
        ("Тинькофф Банк", "Тинькофф"),
        ("В Газпромбанке", "Газпромбанк"),
        ("Росбанк кредиты", "Росбанк"),
    ]

    logger.info("\nТестирование обнаружения банковского паттерна:")
    logger.info("-" * 50)

    for text, expected in test_cases:
        result = scorer.score(text)
        bank_detected = any("bank_pattern" in reason for reason in result.reasons)

        status = "ДА" if bank_detected else "НЕТ"
        expected_status = "НЕТ" if expected.startswith("Нет совпадения") else "ДА"

        logger.info(f"'{text}' -> Обнаружено: {status} | Ожидалось: {expected_status}")

        if expected.startswith("Нет совпадения") and bank_detected:
            logger.warning("  ⚠️  ВНИМАНИЕ: ЛОЖНОЕ СРАБАТЫВАНИЕ!")
        elif not expected.startswith("Нет совпадения") and not bank_detected:
            logger.error("  ❌ ОШИБКА: ПРОПУСК!")

    logger.info("\n" + "=" * 80)
    logger.info("Детали паттерна:")
    logger.info("Старый: альфа[\\s-]?банк\\w*")
    logger.info("Новый:  альфа[\\s-]?банк + (а|у|ом|е|ы|и|ов|ам|ами)?")
    logger.info("=" * 80)


if __name__ == "__main__":
    # Setup logging for test output
    setup_logging()

    logger.info("Starting test_bank_pattern_cases...")
    test_bank_pattern_cases()
    logger.info("Test completed.")
