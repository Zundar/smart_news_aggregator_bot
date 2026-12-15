import codecs
import os
import sys

# Add project root to path
sys.path.append(os.getcwd())

from bot.logic import sanitize_html

# Test content from the issue, containing problematic attributes
bad_html = """
<p>Forwarded From <b><a href="https://t.me/AlfaBank/3521">Альфа-Банк</a></b></p><p><b>Упал — вставай. Встал — катайся на фирменном Альфа-Катке. Открыли его с Ильёй Авербухом и проектом Сделано в Москве</b> <tg-emoji emoji-id="5231147734190269621"><span class="emoji">❤️</span></tg-emoji><span class="emoji">⛸</span><br><br>Центр Москвы вдруг стал местом, где никто не спешит. Лёгкий мороз, огни и лёд — так мы <b>открыли флагманский Альфа-Каток на Болотной площади</b>.<br><br>Кто-то впервые завязывал коньки. Рядом угощались горячим чаем. У <b>барабана суперкэшбэка</b> спорили на удачу, у гравировок задерживались — все хотели заполучить <b>кастомную Альфа-Карту на память</b>.<br><br>А потом — волшебство. <b>Ледовое шоу Ильи Авербуха</b> собрало вокруг катка всю площадь. На льду — <b>Алексей Ягудин</b>, <b>Татьяна Тотьмянина</b>, <b>Максим Маринин</b> и не только. Пируэты, поддержки, восторг.<br><br>Альфа-Катки, похожие на новогодние открытки, работают в <a href="https://alfa.me/aBYPis" target="_blank" rel="noopener" onclick="return confirm('Open this link?\\n\\n'+this.href);"><u>16 городах</u></a> по всей стране. Можно кататься <b>бесплатно или с кэшбэком 20% по всем картам Альфа-Банка</b>. Лёд волшебный — редактор канала кататься не умеет, но даже у него получилось <tg-emoji emoji-id="5197449768678212298"><span class="emoji">⛸</span></tg-emoji><br><br><a href="https://t.me/alfabank" target="_blank">@alfabank</a></p>
"""


def main() -> None:
    cleaned = sanitize_html(bad_html)

    # Set encoding for output to avoid UnicodeEncodeError in PowerShell
    if sys.stdout.encoding != "utf-8" and hasattr(sys.stdout, "buffer"):
        sys.stdout = codecs.getwriter("utf-8")(sys.stdout.buffer)

    print(f"Original len: {len(bad_html)}")
    print(f"Cleaned len: {len(cleaned)}")

    # validation
    if "onclick" in cleaned:
        print("FAIL: onclick found")
    else:
        print("PASS: onclick removed")

    if 'target="' in cleaned:
        print("FAIL: target found")
    else:
        print("PASS: target removed")

    print("-" * 20)
    print(cleaned[:500])  # Print first 500 chars


if __name__ == "__main__":
    main()
