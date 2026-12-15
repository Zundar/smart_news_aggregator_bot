from bs4 import BeautifulSoup


def sanitize_html(html_content: str) -> str:
    """
    Sanitize HTML content for Telegram.
    - Removes unsupported tags (keeps content).
    - Removes unsupported attributes.
    - Converts <br> to newline.
    """
    if not html_content:
        return ""

    allowed_tags = {
        "a",
        "b",
        "strong",
        "i",
        "em",
        "u",
        "ins",
        "s",
        "strike",
        "del",
        "code",
        "pre",
        "blockquote",
        "tg-emoji",
        "tg-spoiler",
        "span",
    }

    allowed_attrs = {
        "a": ["href"],
        "tg-emoji": ["emoji-id"],
        "code": ["class"],
        "span": ["class"],  # Telegram mostly supports class="tg-spoiler"
    }

    soup = BeautifulSoup(html_content, "html.parser")

    for tag in soup.find_all(True):
        # Handle <br> specifically
        if tag.name == "br":
            tag.replace_with("\n")
            continue

        if tag.name not in allowed_tags:
            # Unwrap tag (keep content, remove tag)
            tag.unwrap()
            continue

        # Clean attributes
        current_attrs = list(tag.attrs.keys())
        allowed = allowed_attrs.get(tag.name, [])
        for attr in current_attrs:
            if attr not in allowed:
                del tag[attr]

    return str(soup)


# Test content from the issue
bad_html = """
<p>Forwarded From <b><a href="https://t.me/AlfaBank/3521">Альфа-Банк</a></b></p><p><b>Упал — вставай. Встал — катайся на фирменном Альфа-Катке. Открыли его с Ильёй Авербухом и проектом Сделано в Москве</b> <tg-emoji emoji-id="5231147734190269621"><span class="emoji">❤️</span></tg-emoji><span class="emoji">⛸</span><br><br>Центр Москвы вдруг стал местом, где никто не спешит. Лёгкий мороз, огни и лёд — так мы <b>открыли флагманский Альфа-Каток на Болотной площади</b>.<br><br>Кто-то впервые завязывал коньки. Рядом угощались горячим чаем. У <b>барабана суперкэшбэка</b> спорили на удачу, у гравировок задерживались — все хотели заполучить <b>кастомную Альфа-Карту на память</b>.<br><br>А потом — волшебство. <b>Ледовое шоу Ильи Авербуха</b> собрало вокруг катка всю площадь. На льду — <b>Алексей Ягудин</b>, <b>Татьяна Тотьмянина</b>, <b>Максим Маринин</b> и не только. Пируэты, поддержки, восторг.<br><br>Альфа-Катки, похожие на новогодние открытки, работают в <a href="https://alfa.me/aBYPis" target="_blank" rel="noopener" onclick="return confirm('Open this link?\\n\\n'+this.href);"><u>16 городах</u></a> по всей стране. Можно кататься <b>бесплатно или с кэшбэком 20% по всем картам Альфа-Банка</b>. Лёд волшебный — редактор канала кататься не умеет, но даже у него получилось <tg-emoji emoji-id="5197449768678212298"><span class="emoji">⛸</span></tg-emoji><br><br><a href="https://t.me/alfabank" target="_blank">@alfabank</a></p><img src="https://cdn4.telesco.pe/file/..." width="147" height="219" referrerpolicy="no-referrer"><img src="..." ...><blockquote><b>Video is too big</b><br><img src="..."></blockquote>
"""

print(f"Original len: {len(bad_html)}")
cleaned = sanitize_html(bad_html)
print(f"Cleaned len: {len(cleaned)}")
print("-" * 20)
print(cleaned)
print("-" * 20)
