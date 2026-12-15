import os
import sys

# Добавляем корневую директорию проекта в sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bot.logic import sanitize_html


def test_quote_conversion() -> None:
    print("Running test_quote_conversion...")

    # Тестовый случай 1: Див с классом rsshub-quote
    html_input_1 = 'Текст поста<div class="rsshub-quote">Цитируемый текст</div>'
    result_1 = sanitize_html(html_input_1)

    print("Test 1 (rsshub-quote):")
    print(f"  Input:  {html_input_1}")
    print(f"  Output: {result_1}")
    assert "<blockquote>" in result_1
    assert "</blockquote>" in result_1
    assert "div" not in result_1
    print("  ✅ Passed")

    # Тестовый случай 2: Див с классом quote
    html_input_2 = 'Текст<div class="quote">Цитата</div>'
    result_2 = sanitize_html(html_input_2)

    print("\nTest 2 (quote):")
    print(f"  Input:  {html_input_2}")
    print(f"  Output: {result_2}")
    assert "<blockquote>" in result_2
    assert "div" not in result_2
    print("  ✅ Passed")

    # Тестовый случай 3: Вложенные теги внутри цитаты (должны сохраниться)
    html_input_3 = 'Пост<div class="rsshub-quote"><b>Жирный</b> и <i>курсив</i></div>'
    result_3 = sanitize_html(html_input_3)

    print("\nTest 3 (nested tags):")
    print(f"  Input:  {html_input_3}")
    print(f"  Output: {result_3}")
    assert "<blockquote><b>Жирный</b> и <i>курсив</i></blockquote>" in result_3
    print("  ✅ Passed")

    # Тестовый случай 4: Несколько классов, один из которых rsshub-quote
    html_input_4 = '<div class="some-class rsshub-quote other-class">Много классов</div>'
    result_4 = sanitize_html(html_input_4)

    print("\nTest 4 (multiple classes):")
    print(f"  Input:  {html_input_4}")
    print(f"  Output: {result_4}")
    assert "<blockquote>Много классов</blockquote>" in result_4
    print("  ✅ Passed")


if __name__ == "__main__":
    import io

    # Force UTF-8 for output
    if sys.platform == "win32":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

    try:
        test_quote_conversion()
        print("\nAll tests passed successfully!")
    except AssertionError as e:
        print(f"\n[ERROR] Test failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] An error occurred: {e}")
        sys.exit(1)
