import asyncio
import io
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

import feedparser

from core.config import config

# Fix console encoding for Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from database.models import Message
from ml.scoring import AdScorer, MemeScorer
from services.ingestion_schemas import RawPost
from services.post_delivery import PostDeliveryService
from services.sources import SourceInfo
from services.telegram_rss import TelegramRSSSource

# Custom samples list
XML_SAMPLES = [
    # Original sample
    """
    <item>
        <title>🖼 ⚡️ Discord ДЛЯ СЛАБЫХ ПК появился в сети — умельцы создали БЕСПЛАТНЫЙ клиент Dorion, к...</title>
        <description>&lt;p&gt;&lt;tg-emoji emoji-id=&quot;5427265471458071935&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;
        ⚡️&lt;/span&gt;&lt;/tg-emoji&gt; &lt;b&gt;Discord ДЛЯ СЛАБЫХ ПК появился в сети&lt;/b&gt; —
        умельцы создали БЕСПЛАТНЫЙ клиент Dorion,&lt;b&gt; который жрет в 60 РАЗ МЕНЬШЕ оперативы &lt;/b&gt;&lt;br&gt;&lt;br&gt;
        Вот какие у него есть фишки:&lt;br&gt;&lt;/p&gt;&lt;blockquote expandable=&quot;&quot;&gt;&lt;tg-emoji emoji-id=&quot;
        5418206758365574104&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;➖&lt;/span&gt;&lt;/tg-emoji&gt;
        Оптимизирует Дискорд, уменьшая потребление ОЗУ, и ГЛАВНОЕ: исправляя утечки памяти, из-за которых Discord
        мог &lt;a href=&quot;https://t.me/c/2215996517/28344&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot; onclick=&quot;return confirm(&#39;Open this link?\n\n&#39;+this.href);&quot;&gt;
        жрать&lt;/a&gt; до 94 гигов памяти. Многие юзеры пишут, что потребление оперативки с этой тулзой редко
        поднимается выше 40 мб&lt;br&gt;&lt;br&gt;&lt;tg-emoji emoji-id=&quot;5418206758365574104&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;emoji&quot;&gt;➖&lt;/span&gt;&lt;/tg-emoji&gt;
        Добавили полную поддержку тем из Better Discord. Скачать их вы можете &lt;a href=&quot;
        https://betterdiscord.app/themes&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot; onclick=&quot;return confirm(&#39;Open this link?\n\n&#39;+this.href);&quot;&gt;
        тут&lt;/a&gt; или же просто найти в инете&lt;br&gt;&lt;br&gt;&lt;tg-emoji emoji-id=&quot;5418206758365574104&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;➖&lt;/span&gt;&lt;/tg-emoji&gt;
        Поддержка ЛЮБЫХ плагинов из других модов. Кстати подборку еб#йших расширений можете найти &lt;a href=&quot;
        https://t.me/c/2215996517/28431&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot; onclick=&quot;return confirm(&#39;Open this link?\n\n&#39;+this.href);&quot;&gt;тут&lt;/a&gt;&lt;br&gt;&lt;br&gt;&lt;tg-emoji emoji-id=&quot;5418206758365574104&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;➖&lt;/span&gt;&lt;/tg-emoji&gt;
        Возможность создавать кастомные бинды для чатов, сообщений и различных кнопок&lt;br&gt;&lt;br&gt;&lt;tg-emoji emoji-id=&quot;5418206758365574104&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;➖&lt;/span&gt;&lt;/tg-emoji&gt;
        Намного меньше вес и авточистка кэша, прога никогда не будет занимать на диске много места &lt;br&gt;&lt;br&gt;&lt;tg-emoji emoji-id=&quot;5418206758365574104&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;➖&lt;/span&gt;&lt;/tg-emoji&gt;
        Исправлены многие баги Дискорда&lt;br&gt;&lt;br&gt;&lt;tg-emoji emoji-id=&quot;5418206758365574104&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;➖&lt;/span&gt;&lt;/tg-emoji&gt;
        Постоянно обновляется&lt;br&gt;&lt;br&gt;&lt;tg-emoji emoji-id=&quot;5418206758365574104&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;➖&lt;/span&gt;&lt;/tg-emoji&gt;
        Прога есть на Windows, MacOS, и Linux&lt;br&gt;&lt;br&gt;&lt;tg-emoji emoji-id=&quot;5418206758365574104&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;➖&lt;/span&gt;&lt;/tg-emoji&gt; &lt;b&gt;
        У тулзы открытый код, ВИРУСОВ НЕТ и за неё НЕ ЗАБАНЯТ&lt;/b&gt;&lt;/blockquote&gt;&lt;br&gt;&lt;br&gt;
        По факту эта имба подойдет вообще всем, поскольку утечки памяти и баги доставляет проблемы и на мощных системах.
        Поэтому качаем &lt;a href=&quot;https://github.com/SpikeHD/Dorion/&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot; onclick=&quot;return confirm(&#39;Open this link?\n\n&#39;+this.href);&quot;&gt;тут&lt;/a&gt;&lt;br&gt;&lt;br&gt;&lt;tg-emoji emoji-id=&quot;5298737784851275372&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;🎚️&lt;/span&gt;&lt;/tg-emoji&gt; &lt;a href=&quot;https://t.me/nfaqs&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot; onclick=&quot;return confirm(&#39;Open this link?\n\n&#39;+this.href);&quot;&gt;Вступить в Нейросекту&lt;/a&gt;&lt;p&gt;&lt;/p&gt;&lt;img src=&quot;https://cdn4.telesco.pe/file/PHMkLyXarJRdZKFZh3KTbHvCrEIatbgYp07gA51VdZxTgED2Nb-EXVAzzhtCbX36m8zzF0n51vW7eIX2BEgm_WoiyAPzRuhRjwhhwnVqzAOaG-FsFEqZ6BMzZdlsYKvslRIiFTtOzQ-l9RT3V26SOhqjhrtLNfZ3NmhcjrCioVs8etuXag9ZvlhAEicI57B6ZKLZquqRad_eyxltz4y16eW_jONgUo76967RR8YZOxgMJGh0jYZFjVnQTp6yIiDfeyb0UNTdaOKbVH5x4UZxlDcCbtIvwigyC6EJjFpD18zjTYQZ4btKd7XF4ZBdjoMxVuK3HHVzG9vDoKPZFoR8Ig.jpg&quot; width=&quot;800&quot; height=&quot;800&quot; referrerpolicy=&quot;no-referrer&quot;&gt;</description>
        <link>https://t.me/nfaqs/10865</link>
        <guid isPermaLink="false">https://t.me/nfaqs/10865</guid>
        <pubDate>Thu, 01 Jan 2026 19:22:01 GMT</pubDate>
    </item>
    """,
    # Hard Promo sample
    """
    <item>
        <title>Казино 777: Получи 100 000 руб прямо сейчас! 🔥💰</title>
        <description>Зарабатывай легко! Регистрируйся по ссылке: t.me/casino_mega_win. Кредиты под 0% для всех новых игроков! erid: 12345</description>
        <link>https://t.me/whackdoor/123</link>
        <pubDate>Thu, 01 Jan 2026 21:00:00 GMT</pubDate>
    </item>
    """,
    # Meme sample
    """
    <item>
        <title>Жиза</title>
        <description>Когда пытаешься починить прод Банка в 2 часа ночи 🤡😂 &lt;img src=&quot;https://example.com/meme.jpg&quot; /&gt;</description>
        <link>https://t.me/memeschannel/456</link>
        <pubDate>Fri, 02 Jan 2026 01:00:00 GMT</pubDate>
    </item>
    """,
    # sample
    """
		<item>
			<title>🖼 Лыжи, сноуборд или коньки?</title>
			<description>&lt;p&gt;Лыжи, сноуборд или коньки? &lt;br&gt;&lt;br&gt;На интерактивной карте от Т-Банка для каждого найдется зимний отдых по душе. Собрали места в городах России, где можно покататься с выгодой. &lt;br&gt;&lt;br&gt;Подробности на &lt;a href=&quot;https://winter-tbank.ru/?utm_source=telegram&amp;amp;utm_medium=ntv.fix&amp;amp;utm_campaign=brand_ntv_bf_all_tg_fix_nyactivities_1225_rus_cdev_web_cnl.naebnet&amp;amp;erid=2W5zFJ5bp6L&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot; onclick=&quot;return confirm(&#39;Open this link?\n\n&#39;+this.href);&quot;&gt;сайте.&lt;/a&gt;&lt;/p&gt;&lt;img src=&quot;https://cdn4.telesco.pe/file/YGhZtfSv3B6h_uXMm5v1MDYqJLks3Gy_aGh2yURqa0oVlsbhfqxxkZeInU_d3woi1Gg3HeY-fyVPfF5WmZv85Yk9etUCpzhWxHzt52GyrjXmTPIZP6MrHrddjGZ-bKObb-Dkzc2JmJoE4fBS0JAVywK7jXqgjs9OlBS-cxaxZSELGQBZOJQpNRR_NyIwdew88YSahHlGhr4fSSQai8O244z8nHJsie0EinGaB1taMTOSVic6cZrrjyF7a2z7B0a4koxs5GLYYta1_eUFJF46D0VlYVWtwuam9ujZcWAnu-XDpUwvnCTRTegAvyqHPQo4hlU-xna5T_BrBUbcrRk1DQ.jpg&quot; width=&quot;800&quot; height=&quot;480&quot; referrerpolicy=&quot;no-referrer&quot;&gt;</description>
			<link>https://t.me/naebnet/14048</link>
			<guid isPermaLink="false">https://t.me/naebnet/14048</guid>
			<pubDate>Sat, 03 Jan 2026 13:51:58 GMT</pubDate>
			<author>Sponsored</author>
		</item>
    """,
    """
		<item>
			<title>Маск под Новый год много разных громких заявлений накидал, но вот это — серьезная ...</title>
			<description>&lt;p&gt;Маск под Новый год много разных громких заявлений накидал, но вот это — серьезная заявка, и интересно будет следить за ее исполнением. Его любимый Neuralink с момента получения разрешений на имплантацию своего нейрошунта людям провел операции на 12 пациентах; все — успешные. Это был очень ограниченный, буквально штучный,  пилот. &lt;br&gt;Но вот теперь Маск обещает в наступившем году переход к массовому производству шунтов и к полной автоматизации самой хирургической операции по их имплантации в мозг пациентов. Надо отдать ему должное: при всех подчас завиральных обещаниях, Маск как никто силен в организации массового технологичного производства много чего сложного: от автомобилей до спутников и космических ракет. Так что…&lt;br&gt;&lt;a href=&quot;https://money.usnews.com/investing/news/articles/2025-12-31/musk-says-neuralink-to-start-high-volume-production-of-interface-devices-by-2026&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot; onclick=&quot;return confirm(&#39;Open this link?\n\n&#39;+this.href);&quot;&gt;https://money.usnews.com/investing/news/articles/2025-12-31/musk-says-neuralink-to-start-high-volume-production-of-interface-devices-by-2026&lt;/a&gt;&lt;/p&gt;&lt;blockquote&gt;&lt;b&gt;US News &amp;amp; World Report&lt;/b&gt;&lt;br&gt;&lt;b&gt;&lt;a href=&quot;https://money.usnews.com/investing/news/articles/2025-12-31/musk-says-neuralink-to-start-high-volume-production-of-interface-devices-by-2026&quot;&gt;Neuralink Plans &#39;High-Volume&#39; Brain Implant Production by 2026, Musk Says&lt;/a&gt;&lt;/b&gt;&lt;br&gt;&lt;p&gt;BENGALURU, Dec 31 (Reuters) - Elon ‌Musk&#39;s brain implant company ‌Neuralink will start &quot;high-volume production&quot; of brain-computer interface devices and move to an entirely ‍automated surgical procedure in 2026, Musk said in a post ⁠on the social media…&lt;/p&gt;&lt;img src=&quot;https://cdn4.telesco.pe/file/cl9uxNp5G319wwFjRBgqS13FzH_qXjzaQBJTxayhWtIhMysmadeEUi4iURH1mO0s6dYbiaAWmXdM-9gnK-Cub7lIe-UA8VthDpmOQt8bQ7itAkwSSgY-SiQPztlxgCnovmHnXuQ54m49gTelUVfDLHS1cdoeMyLIa5xUydoCCm5PsG2UUyUCjcdpoo2LfYSUwSac1bxvg1noHb5i2x2X-nqXXnbUMY_TFpNRKHiDKi743CVvC6EvCUT2WsHOWbqmxzSiSVL6BvEKO213NTkYtzyJ_pVMW9NGrk8lUmRccuFDaHGPgC6DBXiQ_5sWVnTg3aKwz22Eb7LrtVIK59JhCA.jpg&quot; referrerpolicy=&quot;no-referrer&quot;&gt;&lt;/blockquote&gt;</description>
			<link>https://t.me/techsparks/5386</link>
			<guid isPermaLink="false">https://t.me/techsparks/5386</guid>
			<pubDate>Sun, 04 Jan 2026 15:56:53 GMT</pubDate>
		</item>
    """,
    """
		<item>
			<title>🎬 Нейропрожарка</title>
			<description>&lt;p&gt;&lt;b&gt;Нейропрожарка&lt;/b&gt;&lt;br&gt;&lt;br&gt;«44 правила поведения драконов» &lt;span class=&quot;emoji&quot;&gt;🐉&lt;/span&gt; 2D мультфильм с оригинальными песнями&lt;br&gt;&lt;br&gt;Автор: Драко Локхард&lt;br&gt;&lt;br&gt;&lt;a href=&quot;https://www.youtube.com/@DragonSight&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot;&gt;https://www.youtube.com/@DragonSight&lt;/a&gt;&lt;br&gt;&lt;a href=&quot;https://youtu.be/yus3aLEOyH8&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot;&gt;https://youtu.be/yus3aLEOyH8&lt;/a&gt; (этот ролик на YouTube в 4К)&lt;br&gt;тг &lt;a href=&quot;https://t.me/DracoLockhard&quot; target=&quot;_blank&quot;&gt;@DracoLockhard&lt;/a&gt; &lt;br&gt;&lt;br&gt;&lt;br&gt;Прошу оценить мою новую работу, веселый и позитивный анимационный фильм «44 правила поведения драконов». Фильм также содержит оригинальную музыку и две песни, текст для которых был написан без помощи ИИ. Есть полные русские и английские субтитры включая тексты песен.&lt;br&gt;&lt;br&gt;&lt;span class=&quot;emoji&quot;&gt;⏱️&lt;/span&gt; Срок: примерно две недели (10-14 часов в день). Продолжительность мультфильма 18 минут.&lt;br&gt;&lt;br&gt;&lt;span class=&quot;emoji&quot;&gt;🎬&lt;/span&gt; Концепция: Легкая и юморная 2Д традиционная анимация, я работаю в этом жанре.&lt;br&gt;&lt;br&gt;&lt;span class=&quot;emoji&quot;&gt;🔎&lt;/span&gt; Что я использовал: &lt;br&gt;&lt;br&gt;&lt;span class=&quot;emoji&quot;&gt;✅&lt;/span&gt; - Главная героиня и ее сородичи сделаны в 3Д в Blender и в Unreal, конвертированы в рисованный вид в Nano Banana 1, в дальнейшем абсолютно для всех сцен референсы создавались в Nano Banana и в Грок “Edit image”&lt;br&gt;&lt;br&gt;&lt;span class=&quot;emoji&quot;&gt;✅&lt;/span&gt; - Музыка сгенерирована в Tunee и в Suno, все тексты написаны вручную.&lt;br&gt; &lt;br&gt;&lt;span class=&quot;emoji&quot;&gt;✅&lt;/span&gt; - Анимация целиком в Grok Imagine. Ракурсы, движение камеры, липсинк, анимация и мимика – через сложные промпты, комбинированные референсы и с помощью ручного редактирования референсных картинок в Photoshop. &lt;br&gt;Суммарно в Grok Imagine сгенерировано 800+ видеофрагментов, 280 вошли в этот клип, для них использовано порядка 500 референсных картинок.&lt;br&gt;&lt;br&gt;&lt;span class=&quot;emoji&quot;&gt;✅&lt;/span&gt; - 3D эпизоды на фоне финальной песни – из моих предыдущих 3D (не-AI) фильмов.&lt;br&gt;&lt;br&gt;&lt;span class=&quot;emoji&quot;&gt;✅&lt;/span&gt; - Монтаж, овучка, апскейл, цветокор и эффекты в DaVinci.&lt;br&gt;&lt;br&gt;&lt;br&gt;&lt;br&gt;&lt;span class=&quot;emoji&quot;&gt;🐉&lt;/span&gt; Буду крайне признателен за отзывы. Спасибо.&lt;br&gt;&lt;br&gt;&lt;a href=&quot;https://t.me/cgevent&quot; target=&quot;_blank&quot;&gt;@cgevent&lt;/a&gt;&lt;/p&gt;&lt;blockquote&gt;&lt;b&gt;Video is too big&lt;/b&gt;&lt;br&gt;&lt;img src=&quot;https://cdn4.telesco.pe/file/R5_24uCTWX8sKBlqB0BiP791RsBgAoCPfNsCkhvzEAievOwFQ7qCH6j66X48hVhBlcvFncUHK-lhz-t2PW7bHzWFRXLiCX0n2m77wIPav3oT0YP8JfUh5sGe_HH5RWjgWSWqAQ0PuyTN2UlYrv4bmTxDJbSaTAoL9nwLqmyonZ2i8HU8BBuFLzBeTgDZppkGZd7S_VgGqA_XGiGIk-1zsw2IgbtEznlXa5rtsr29PuisY2kPmLsMxJib-8TB8usOaI8WOJpDRMuu9vIh0dg4EmTDvLvAob1VfN039YPVm-UPQvIQv7hl3aBqeHjdG8sE6UmRdQ2ljOCJEUl-bGyf1g&quot; referrerpolicy=&quot;no-referrer&quot;&gt;&lt;/blockquote&gt;</description>
			<link>https://t.me/cgevent/14542</link>
			<guid isPermaLink="false">https://t.me/cgevent/14542</guid>
			<pubDate>Mon, 05 Jan 2026 06:38:02 GMT</pubDate>
			<author>Sergey Tsyptsyn ️️</author>
		</item>
    """,
    """
		<item>
			<title>🎬 Батя просто попросил помочь на пять минут</title>
			<description>&lt;p&gt;Батя просто попросил помочь на пять минут&lt;br&gt;&lt;br&gt;&lt;tg-emoji emoji-id=&quot;5310155547385809462&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;👍&lt;/span&gt;&lt;/tg-emoji&gt; &lt;a href=&quot;https://t.me/whackdoor&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot; onclick=&quot;return confirm(&#39;Open this link?\n\n&#39;+this.href);&quot;&gt;Бэкдор&lt;/a&gt;&lt;/p&gt;&lt;video src=&quot;https://cdn4.telesco.pe/file/457068d972.mp4?token=Ah82EKPzo_dKot2wtAne3WI7TRjunooHZGgTqdO6UClVyhPuvbdBLg1gSXAxNRkKk5Sllbufb2im-N8mvq-1bGyKKcm8MKid63er0lV19cyrnllke7X4-784y8GucGSrFjszKtFMpHO-qheM45OV5SqeVS-QltlZvNIX26xQjQ6CfrLpstiIa2uNCO51w2qdRQG95CLz8bjiPEegjlF9_IhpbkIjL0mTd5SKr_RXHsVCx4LqNMLDy52Xel0_5_HgT8o9o4PNHV1NC1cCiug3aVoo0TWyfUrAjpQ9hQAgsEGSCsaniMv1dr5xVdOx8FnaKZNAru0IZZbCoMgOqTo5gw&quot; controls=&quot;controls&quot; poster=&quot;https://cdn4.telesco.pe/file/LCYcEZzOTI8qePtwhBeH8sbcjBgzh6_JYOBpKd9MZUajsYWREK1VDD5PuF1ZP_fTL7AcwOynDmxkZwpfEg5yamoXTVfO5BoR1KZycMe2hUq-odvEjhyOzLrlYjRchP5L94GE20lBtZzvpBu3JGkkmitXx6MKwO_wD1gO9Dltai--4wdT7Z2HnXviRfUvnggzUwqYq87UGm1fCsOhKAoop3o8sYkV0AEv5aPo-O2N17TwR68WALEt7hwHnDplav1ZrbiD9jeo--o3grRekaJo2aOyl3OE8syp0md420J8nWzBcTS85m1HKyxBqjHQwNOG4Ht1dZcQdGwBL1DuyQ0sMw&quot; style=&quot;width: 100%&quot;&gt;&lt;/video&gt;</description>
			<link>https://t.me/whackdoor/25377</link>
			<guid isPermaLink="false">https://t.me/whackdoor/25377</guid>
			<pubDate>Mon, 05 Jan 2026 09:39:46 GMT</pubDate>
		</item>
    """,
    # Twitter sample with images in description
    """
		<item>
			<title>Там какой-то мрак, там фонд пишет, что у него кто-то отравили уже (на сейчас) 34 кошки,...</title>
			<description>Там какой-то мрак, там фонд пишет, что у него кто-то отравили уже (на сейчас) 34 кошки, и что это целенаправленно и очень изощрено&lt;br&gt;&lt;img width=&quot;988&quot; height=&quot;1122&quot; style=&quot;&quot; src=&quot;https://pbs.twimg.com/media/G95UIBLXIAAsbQi?format=jpg&amp;amp;name=orig&quot; referrerpolicy=&quot;no-referrer&quot;&gt;&lt;br&gt;&lt;img width=&quot;954&quot; height=&quot;1164&quot; style=&quot;&quot; src=&quot;https://pbs.twimg.com/media/G95UJg4WYAA1CBF?format=jpg&amp;amp;name=orig&quot; referrerpolicy=&quot;no-referrer&quot;&gt;&lt;div class=&quot;rsshub-quote&quot;&gt;&lt;br&gt;&lt;br&gt;Оруэлл и Замятин: Мне ужасно больно это писать, но кот Гриша вчера скончался от отравления.&lt;br&gt;https://t.me/kusochekschastya_ru/32446&lt;br&gt;&lt;/div&gt;</description>
			<link>https://x.com/YLatynina/status/2008135186513625393</link>
			<guid isPermaLink="false">https://twitter.com/YLatynina/status/2008135186513625393</guid>
			<pubDate>Mon, 05 Jan 2026 11:15:12 GMT</pubDate>
			<author>Yulia Latynina</author>
		</item>
    """,
    """
		<item>
			<title>🔁🖼 Продолжаю ковырять интернет на наличие любопытных штук которые можно купить...</title>
			<description>&lt;p&gt;Forwarded From &lt;b&gt;&lt;a href=&quot;https://t.me/denissexy/7317&quot;&gt;Denis Sexy IT 🤖&lt;/a&gt;&lt;/b&gt;&lt;/p&gt;&lt;p&gt;Продолжаю ковырять интернет на наличие &lt;i&gt;любопытных&lt;/i&gt; штук которые можно купить онлайн (просто так), и наткнулся на &lt;a href=&quot;https://www.bizquest.com/buy-a-business-for-sale/search/&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot; onclick=&quot;return confirm(&#39;Open this link?\n\n&#39;+this.href);&quot;&gt;сайт по продаже небольших бизнесов&lt;/a&gt; в США:&lt;br&gt;за ~200$ тысяч можно купить бар в Техасе, за ~1М$ прачечную в Нью-Йорк, заправку за ~300к$ и тп., бизнесы реальны и работают прямо сейчас.&lt;br&gt;&lt;br&gt;И пришла идея, на случай если я стану возмутительно богатым:&lt;br&gt;&amp;gt; Берем GPT5 которая через годик-два выйдет&lt;br&gt;&amp;gt; Прописываем ей роли агентов нужные для управления бизнесом (допустим, тратим на автоматизацию этого всего много времени и весь бек-офис забираем на автоматизацию) &lt;br&gt;&amp;gt; Начинаем скупать бизнесы какие только можно, желательно так, чтобы там уже был персонал и лично ничего смотреть не нужно было бы&lt;br&gt;&amp;gt; …&lt;br&gt;&amp;gt; Профит&lt;br&gt;&lt;br&gt;Идея в том, что GPT5 модель сможет управлять бизнесом эффективнее человека, если научиться ей передавать ключевые метрики (в чем главная проблема).&lt;br&gt;&lt;br&gt;Персонал и менеджеры коммуницируют с «&lt;i&gt;заморским&lt;/i&gt;» владельцем через почту, и не в курсе что он нейронка &lt;span class=&quot;emoji&quot;&gt;🌚&lt;/span&gt; нейронка же  присылает инструкции по следующим шагам для ключевых менеджеров.&lt;br&gt;&lt;br&gt;Забавно, что мы достаточно близки к такому в реальности – я иногда скармливаю экспорты данных нашего стартапа по продуктовым метрикам, или финансовым показателям, и модель выдает разумные рекомендации (вторая картинка) или советы по улучшению бизнеса, которые я уже исполняю (если они уместны). То есть технически, это все очень реализуемо даже сейчас, если сильно заморочиться.&lt;br&gt;&lt;br&gt;Я уверен идея не нова и &lt;i&gt;понравится всем ИИ-алярмистам &lt;/i&gt;&lt;tg-emoji emoji-id=&quot;5449698107119904829&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;😃&lt;/span&gt;&lt;/tg-emoji&gt;&lt;br&gt;&lt;br&gt;Ну и еще выглядит так, что капитализм правда уязвим к таким моделям ИИ, это еще не общий искусственный интеллект, но уже можно представить как такой тул захватывал бы рынки где угодно. &lt;br&gt;&lt;br&gt;Интересно, запретят ли государства такую авто-монополию в целом &lt;tg-emoji emoji-id=&quot;5472223741708606653&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;☕️&lt;/span&gt;&lt;/tg-emoji&gt;&lt;/p&gt;&lt;img src=&quot;https://cdn4.telesco.pe/file/DNS5YXRqbXOGjKp5R4NI-UejWg4Z8i-cilNqXyghwuYuHMkDz9FNcddFpsPdqTaloGqtgwc9-463rnH3ol6e97lZaEElQnfvsgG8OaCjeaLmkRtVlY8P3UWxIk0t76wgNbhCBGfDTBNkngfoO9axsY0ZENYMpBVC8y6ImUIhledAoCYiiCcJ6bg0GIcfa6P_7qEmRmzVYqJmZ4DiCsLROiUPKoST_k7dKpj_LrBTTIgxkQ6ozyQvGGvoXHUajrpoNVA-b_JcfHhXnpl1n7KOgTJVEC04CHZjCD7aSGF_10bo0cIjXFRfOfDksQKLYUd7xolNOkhEbvFMf81MiYoShg.jpg&quot; width=&quot;235&quot; height=&quot;320&quot; referrerpolicy=&quot;no-referrer&quot;&gt;&lt;img src=&quot;https://cdn4.telesco.pe/file/pRNgQWERFPCFx6djtwwjTeWYniDbqH5IFhWnBQx7gl9clix50aen1s1qP_hyrLHrF7el5IrO54cEEjXsoK-v3sYFlKaHelZW2jYdcqWd08j6C9q43NKAMGELfDIRw9md7vsBQdkgYYUC4ruujQKSgQjYPL9MleatVMgZsQh75V76oY-5RRRIwDMPf-PRPMe1O8IeOGkuxdb8Kro8nWpBB98nJsfvDRFDtwaWBAtT2WlQL5iW_UZXgdixGIw2MzdV3sOhIuch5EMhmMcxakYSmMoHkIs7Mekw-D74nEG7yyRUhlyjSehhhdv8BhgWaJTxwyHbu4Gbl66fmV9Jqtk9RQ.jpg&quot; width=&quot;216&quot; height=&quot;320&quot; referrerpolicy=&quot;no-referrer&quot;&gt;</description>
			<link>https://t.me/seeallochnaya/3261</link>
			<guid isPermaLink="false">https://t.me/seeallochnaya/3261</guid>
			<pubDate>Mon, 05 Jan 2026 16:12:06 GMT</pubDate>
		</item>

    """,
    """
		<item>
			<title>2029 год: конец эпохи дешевого бизнеса в России</title>
			<description>&lt;p&gt;&lt;b&gt;2029 год: конец эпохи дешевого бизнеса в России&lt;/b&gt;&lt;br&gt;&lt;br&gt;На днях разлетелось &lt;a href=&quot;https://t.me/dmitrynikotin/42862&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot; onclick=&quot;return confirm(&#39;Open this link?\n\n&#39;+this.href);&quot;&gt;заявление&lt;/a&gt; Зампреда комитета Госдумы по экономической политике Артема Кирьянова: &lt;br&gt;&lt;br&gt;&lt;/p&gt;&lt;blockquote&gt;Я считаю, то, что сегодня называется индивидуальный предприниматель, — морально устаревшая форма налогообложения и ведения бизнеса. Возможно, после подведения итогов по эксперименту, ее не станет. Она была актуальна в 1990-е годы.&lt;/blockquote&gt;&lt;br&gt;&lt;br&gt;Начался плавный прогрев, чтобы поменять правила игры, которые действуют в России последние тридцать лет - малый бизнес не уходит в тень, но за это он платит 6% с доходов или 15% с прибыли. Кажется, эпоха понемногу уходит - казна пустеет, милорд.&lt;br&gt;&lt;br&gt;Логика подсказывает три дальнейших сценария:&lt;br&gt;&lt;br&gt;1. Жесткий: Всех загоняют в ООО с полным НДС и бухгалтерией.&lt;br&gt;&lt;br&gt;2. Базовый: Ставки поднимут (до 8-10%) и введут обязательные социальные взносы.&lt;br&gt;&lt;br&gt;3. Оптимистичный: Режим разделят на сословия (фрилансеры отдельно, таксисты отдельно, бизнес отдельно).&lt;br&gt;&lt;br&gt;Остаться в стороне - мол, да мне на этих бизнесменов все равно, глупо, потому что любое повышение налогов на бизнес всегда оплачивает конечный потребитель. &lt;br&gt;&lt;br&gt;После такого закручивания гаек цены вырастут на 5-10%, так как все самозанятые и ИПэшники без работников будут платить государству больше из своего кармана. И эти расходы они включат в свой чек.&lt;br&gt;&lt;br&gt;Тренд на увеличение налогового давления на всех неизбежен - нефть дешевая, рубль крепкий, экономика растет всего на 1% в год, санкции снимать не торопятся, лучший сценарий в геополитике сейчас - сверхосторожный оптимизм.&lt;br&gt;&lt;br&gt;Поэтому сигнал дан, и пока есть окно возможностей длиной в три-пять лет. Ниже - как оно выглядит.&lt;br&gt;&lt;br&gt;&lt;b&gt;Для предпринимателей:&lt;/b&gt;&lt;br&gt;&lt;br&gt;а) Если ваша бизнес-модель еле держится за счет упрощенки или полусерых схемах - это мертвый бизнес. Меняйте нишу или подход к работе - чем раньше это сделаете, тем сильнее будете благодарить себя, что в свое время прочитали этот пост.&lt;br&gt;&lt;br&gt;б) Готовьтесь к НДС и ООО. Хотя бы морально. Учитесь работать с НДС, начинайте искать бухгалтера.&lt;br&gt;&lt;br&gt;в) Автоматизируйте работу. Люди - это дорого. Социальный взносы - это больно. Порезать косты можно за счет автоматизации рутины через нейронки.&lt;br&gt;&lt;br&gt;&lt;b&gt;Для наемных сотрудников и фрилансеров:&lt;/b&gt;&lt;br&gt;&lt;br&gt;а) Газуйте сейчас, пока действуют ставки для самозанятых  (4-6%). Формируйте капитал, а не транжирьте деньги, будто зима никогда не настанет. Сейчас ваше золотое время, которого скоро не будет.&lt;br&gt;&lt;br&gt;б) Повышайте квалификацию. Дешевых сотрудников заменят нейронки, а дорогих и квалифицированных бизнес будет беречь, какими бы ни были налоги.&lt;br&gt;&lt;br&gt;Трезвый взгляд, сохраняющий нервы, такой: 2029 год - это не конец света. Это вынужденный переход к более взрослой, дорогой и прозрачной экономике, даже если вам этого не хочется. &lt;br&gt;&lt;br&gt;На всякий случай. Я НЕ ГОВОРЮ, ЧТО ПОВЫШЕНИЕ НАЛОГОВ - ЭТО ХОРОШО. Я ГОВОРЮ, ЧТО БОЛЬШИНСТВО ИЗ НАС НИКАК НА ЭТО НЕ ПОВЛИЯЕТ, ПОЭТОМУ НАДО СТЕЛИТЬ СОЛОМКУ СЕЙЧАС.&lt;br&gt;&lt;br&gt;Те, кто начнет готовиться в 2026-м - выиграют и сохранят капитал. Те, кто будут думать, что как-то пронесет, и все обойдется, Новый год 2029 проведут в мучительных думах: &quot;Что же мне срочно надо делать?&quot;&lt;br&gt;&lt;br&gt;&lt;i&gt;Дополнительно:&lt;br&gt;&lt;br&gt;1. &lt;/i&gt;&lt;a href=&quot;https://t.me/prostoecon/1343&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot; onclick=&quot;return confirm(&#39;Open this link?\n\n&#39;+this.href);&quot;&gt;&lt;i&gt;Неокрепостное право - конец бесплатного образования.&lt;/i&gt;&lt;/a&gt;&lt;i&gt;&lt;br&gt;2. &lt;/i&gt;&lt;a href=&quot;https://t.me/prostoecon/1327&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot; onclick=&quot;return confirm(&#39;Open this link?\n\n&#39;+this.href);&quot;&gt;&lt;i&gt;Как защититься при покупке квартиры у пенсионерки.&lt;/i&gt;&lt;/a&gt;&lt;i&gt;&lt;br&gt;3. &lt;/i&gt;&lt;a href=&quot;https://t.me/prostoecon/1323&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot; onclick=&quot;return confirm(&#39;Open this link?\n\n&#39;+this.href);&quot;&gt;&lt;i&gt;Кто вы - богатый или бедный?&lt;/i&gt;&lt;/a&gt;&lt;br&gt;&lt;br&gt;&lt;a href=&quot;https://t.me/prostoecon&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot; onclick=&quot;return confirm(&#39;Open this link?\n\n&#39;+this.href);&quot;&gt;Простая экономика&lt;/a&gt;&lt;p&gt;&lt;/p&gt;</description>
			<link>https://t.me/prostoecon/1347</link>
			<guid isPermaLink="false">https://t.me/prostoecon/1347</guid>
			<pubDate>Thu, 04 Dec 2025 05:55:11 GMT</pubDate>
		</item>

    """,
    """
		<item>
			<title>🎬🖼 Мировое обозрение — Rolls‑Royce в мире телеграм‑каналов</title>
			<description>&lt;p&gt;&lt;b&gt;Мировое обозрение&lt;/b&gt; — Rolls‑Royce в мире телеграм‑каналов&lt;br&gt;&lt;br&gt;— Лучшие статьи из мировых СМИ, скрытые за платными подписками&lt;br&gt;&lt;br&gt;&lt;/p&gt;&lt;blockquote&gt;&lt;b&gt;The Economist, Bloomberg, The New Yorker, Foreign Affairs, разные издания Times, The Guardian, The Telegraph, The Washington Post, The Wall Street Journal, Financial Times, Le Figaro, Le Monde, El País, Politico и другие&lt;/b&gt;&lt;/blockquote&gt;&lt;br&gt;&lt;br&gt;— Каждая статья озвучена диктором; можно слушать, если нет времени читать&lt;br&gt;&lt;br&gt;— Эксклюзивный дизайн с возможностью сохранения статей, если нет интернета&lt;br&gt;&lt;br&gt;Мы — за old school.&lt;br&gt;Мы — за качество.&lt;br&gt;Мы — за вкусные лонгриды.&lt;br&gt;&lt;br&gt;&lt;tg-emoji emoji-id=&quot;5472214868306200397&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;0️⃣&lt;/span&gt;&lt;/tg-emoji&gt;&lt;tg-emoji emoji-id=&quot;5474633407340249406&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;1️⃣&lt;/span&gt;&lt;/tg-emoji&gt;&lt;tg-emoji emoji-id=&quot;5472223131823280608&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;2️⃣&lt;/span&gt;&lt;/tg-emoji&gt;&lt;tg-emoji emoji-id=&quot;5474531715399586117&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;3️⃣&lt;/span&gt;&lt;/tg-emoji&gt;&lt;tg-emoji emoji-id=&quot;5471874930234655337&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;4️⃣&lt;/span&gt;&lt;/tg-emoji&gt;&lt;tg-emoji emoji-id=&quot;5474633768117502647&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;5️⃣&lt;/span&gt;&lt;/tg-emoji&gt;&lt;tg-emoji emoji-id=&quot;5472220009382053505&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;6️⃣&lt;/span&gt;&lt;/tg-emoji&gt;&lt;tg-emoji emoji-id=&quot;5472429882958972899&quot;&gt;&lt;span class=&quot;emoji&quot;&gt;8️⃣&lt;/span&gt;&lt;/tg-emoji&gt;&lt;br&gt;&lt;a href=&quot;https://t.me/+Ih0lPQzI8QphMDg0&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot; onclick=&quot;return confirm(&#39;Open this link?\n\n&#39;+this.href);&quot;&gt;Подписаться&lt;/a&gt;&lt;br&gt;&lt;br&gt;&lt;a href=&quot;https://t.me/whalesgohigh/5816?q=%23%D0%BF%D1%80%D0%BE%D0%BC%D0%BE&quot;&gt;#промо&lt;/a&gt;&lt;p&gt;&lt;/p&gt;&lt;img src=&quot;https://cdn4.telesco.pe/file/XnhEtpOddLlGNJnZPkdWfk2JAd5-8gmj-QqO6jBc4omdiqkZYpsU4wncVjSaWQsxQltocLmAmDASOPApNHciWSFrI9R5XXr2xV6WIGe-kagUreebV_wff8PjisWmrz5U12wksPPBa_gMUIAoj6EYdYDScCM9nxDIrFSS6zuPM98dQHOkx3L3qGkPFNHnoT_Q3hboXLK4XWUDJQo5aDuflsyoxy9aZ1yrs_WGN2MHfHCQxY8hi1jQ6lqpnGuWxjLI2RppKQl5bkAXw4NHQ2wPZvO91jeXVQLfZFzJaoVbtpZnWbqfXEplwsF_Xn332EOpkG5jFz3TxDT1b3X9sOfEAg.jpg&quot; width=&quot;224&quot; height=&quot;281&quot; referrerpolicy=&quot;no-referrer&quot;&gt;&lt;img src=&quot;https://cdn4.telesco.pe/file/DcnUjxYTPieBA6veR3Iu_K3fUspL_L5zZRApD7C4Wfroam8oUVNhDmAt3ywKkHeEofzea4uij3rXthWiBTWsFvDNz95qu1oAdPvIxZN-YA6g_1apjV4alElZd_Pb10fwnZFof74_icsv_7v_VLfZqJcldg_mUeoudLDm4HvfIt_Ipb8uJYGwf4OfExphvr23LOf6caBplh1CeRUuiR21khpfkNyYOcV28BcqZhNHjxIcdbnYMeKkOt-chFgIsGNS_NwaPm9liB1zo2HKhm3pEY8Yc6Aok91fySd-hQRpGXClrq0_cScY4A09GJ3ZLm3S7x2vvO_rJyA0H0GabqpmFA.jpg&quot; width=&quot;227&quot; height=&quot;281&quot; referrerpolicy=&quot;no-referrer&quot;&gt;&lt;img src=&quot;https://cdn4.telesco.pe/file/in-3Hpw_mZ3azk7BaTB4RUgKF8ckbba9i92eqEFClV0EXqJ454f2H0hvIBMYXhzZqEE34GIYB8gsZvvGIuFUl5yWdAg4r7uulVayHWPvzNEOZuI1SE8Q4QHiKf-P0NCfNQw-DGlwvrSEjNHbjUUF42-MgbtkY36-oYWvMn1jO0KNrTnbximVc4B5Zev-OccVmgkjvkti_me3nYo1Uk2ZzBeGHjWh2CzFiyf3lGWGkhUZhwz_5VFcrJQpkOoQKY7q0sEfnoHhhLrqirwdot5uZ1Vypr6B6Gt8h56ZmPhaTi2ZHLjznZTRUJLPqWx8fCJ7eAsSdP7gmw8AKI_gP4yn4Q.jpg&quot; width=&quot;116&quot; height=&quot;145&quot; referrerpolicy=&quot;no-referrer&quot;&gt;&lt;img src=&quot;https://cdn4.telesco.pe/file/UAFrwH8gv28DzIadENsD5hbKnecQVAMiS1JdZ6GhF4wvXkiJ1h6jyy7_CJhuzLKwHBJyo8uYG0gkJq2tLSSo-VdBZ8mUZh8otoIswTxPLdXed2O1Ui4eInPPgLs6kzFeIaYAWJWXzEsY5j5RV_4NJ9HJ11sGTnnLfqK2UjiFgIZbr66KrElWrZ60O4L6OMnmHcGwPzLrfRCq_Y3PFW5WnW3gxx0bkwRWukY-UOvPalLO0gIybQtwJrE6M6wUBhF4Sce9Xu8pIi3Wam6g3pPb21hxAIEjF5Tl9wJ38O9EoahoWI6Pd0coP_qVYP55q27f4MP-qEgRXuAl2XJ--nyK0A.jpg&quot; width=&quot;116&quot; height=&quot;145&quot; referrerpolicy=&quot;no-referrer&quot;&gt;&lt;blockquote&gt;&lt;b&gt;Video is too big&lt;/b&gt;&lt;br&gt;&lt;img src=&quot;https://cdn4.telesco.pe/file/VR4GJ2FXA1Gsn-yRK-zpnda9oq5PmDCdD30nQG7lF2hOAwD5kBUGBudLv8QSOzCTvXMo1Xn5sAXupjcjNzsM64Dp6U7DRyLAPMiryLBhhAVq2gG1xTZLTnrIoPwcW9cBZN0KSF6P9BQXNi0VYNwZDoKP8Zr0EMgdUz6AeRQCpqHFLk38VCFmOAklC9EBU_WOXJdlnKuVXSJ5ufZj7V4-XEPZkvitq94DDMxfAP4vmU13zeOENLfr_FBGcxnOIFI6deZnouqd4cel2KBDMYSeNLI-Nd82nuIuLmHVeB297NOngsV_7IROD80GcN5iV2dNPGERHSoD10xrmLM5-IKliw&quot; referrerpolicy=&quot;no-referrer&quot;&gt;&lt;/blockquote&gt;&lt;img src=&quot;https://cdn4.telesco.pe/file/th6TgdngotXVKmMnT7mZkk5iLSZuSTPegfdr0T12tKcWUY2IMaFV8cI7x-rg8sqLUPWQysv8QJG8r7lzvx3qD-i_O8mbd3_6K9tU8qWRgZFi7vDc48DPAFIxlM4RPlkIG1uNinG_2TBNM_WE4XW61KSsRLkwGixis-3-gAjWs5j-2bhXOq51A3Qhbrj1Rj7N7Eu5jaxBrn0IxrsqL4PQlJ_mKVQveNqDdX2lq8FkvRxtxO3lQUyOspTzrLODBM9swdyvx6k0j8Qt99K2F3szmWlKdsTzILCMgxLH_n07bEjR06JkCk42jUtcBi6U1HBz_KeW2fG-x1uoDgk2qZ4utw.jpg&quot; width=&quot;119&quot; height=&quot;145&quot; referrerpolicy=&quot;no-referrer&quot;&gt;&lt;img src=&quot;https://cdn4.telesco.pe/file/QoPQ8egHyFjxNiWZpBvQJv259gWZsl_BUzs7SLA_09HRQVqdeLdDVG8YtpffY09EUUMjlYvzKyLMR7DjfSRtng_lE1eQwtRAN-966FMc9Qr1Xi1xdIMTBz3ikZCvVPpqb_md67gxKKN_Mb4qnjL72NwltiH3nfKegCAl5WLTITMmzk-2ZiLmwNaQvxChbcxz_Ws12NLWtZs_bWfAu-_JCp_ismbg99lCMYzFc0_shcPrRFhBM90UnpEKgjUxiyaHc77fivACWW6PIo4qRwGMr0rZOGK_VtvBBr1z2UtkTmMlzLLyADNHuoJ25MtWRKbRJvL38JeDCnX9Hd7uwLb6AQ.jpg&quot; width=&quot;139&quot; height=&quot;174&quot; referrerpolicy=&quot;no-referrer&quot;&gt;&lt;img src=&quot;https://cdn4.telesco.pe/file/S5WZlNHUQo5gCYH8oJ0Wm4eYgDAJkttv6sVFXlib42FlxpIaYOD9bTq0WsQuhdSEVoY10VAAn4M5zCSziV2k7uoNP8vG6H8V5rwTWtSjZOh3BHeSZUF0eE9VLr7xome56uXW-DchjXIfuDMD1SPjWy3rWQ94e73IZTQ-z1MqQ7F5avSvLN49FAIwj41cNEPhZ2N2epDIr5FpNg6-op9rtgGg145QKssBGLpEuogdF2BW-MmWW3aJFz0xhe6nTE7T8S13WuctOkhdwG0h38YwGGgAGmLHdULeMADjsAlZTS_Gor8nXIny3G4dH9b3WcjPIz8B_KRUpFtING0WJEg8QQ.jpg&quot; width=&quot;139&quot; height=&quot;174&quot; referrerpolicy=&quot;no-referrer&quot;&gt;&lt;video src=&quot;https://cdn4.telesco.pe/file/c3e8395eba.mp4?token=IUohZBQ7RDRD60RRFuxg8768tFfoFLnh_ginJfL8P3KljhRQZ512Rbe5iwbZDydmjuBMijI_snGncqxFdgKlZ4_C3vi8Q7irABOq3oIvflTm_4A88IHkvurQgRRCrAg4r2INPHgSomd9AIulnHbioK5SpfiCPz2VPS7D95cD2_4KVz0uYHnL8BgduJA_war7t0iwjZSiVxpQv7qzoX307xFbqwMmudfgEHk0JW2lSb2g7Z1ajU6QeM4bvbs-QOjVNe6J2DhjWhKxLnAR2S6iZb6IZ_z7xzzmbFiFDqKQ831oawAIXX30yTK2RbDxeFZTdpUxZfL6hhMlcdmdecrFqw&quot; controls=&quot;controls&quot; poster=&quot;https://cdn4.telesco.pe/file/lRyg8bF8lBzh2gR8dnuBFEnIf7bm-FMUgj5jxsd2xmxxH8mbDeIrarL9r9UP3Z2HryMThESjxZ0qpXf5TRtqOYwG36OFAzyc4rFOmfQX9_4r-f6IkdMA33th5xWBLkjPtfx2vY5tUI54NCZepnv91buGqzU-QSllAV-ookRMYjPeN_pfHw4LkGRKUNkgXsp4fQ9heuDMq6_ts7iAVGdAvAjRnCJxYvgrPfjZrcLGjUN1y15vteXKFNTNEASkrxJ3E0DVY_Pk0QNSXkLH2ew-kcm4xXyFJa5V5aAH-KL7-j7DRlYnfPiyWGZeaGoMjQRMgBi8txhdQNbfcl0VuzLpkw&quot; style=&quot;width: 100%&quot;&gt;&lt;/video&gt;</description>
			<link>https://t.me/whalesgohigh/5816</link>
			<guid isPermaLink="false">https://t.me/whalesgohigh/5816</guid>
			<pubDate>Mon, 29 Dec 2025 15:58:50 GMT</pubDate>
		</item>
    """,
]


async def run_simulation(xml_item: str, idx: int) -> None:
    print(f"\n{'=' * 30} SAMPLE #{idx + 1} {'=' * 30}")

    # 1. Parse XML
    rss_wrapper = f'<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel>{xml_item}</channel></rss>'
    feed = feedparser.parse(rss_wrapper)

    if not feed.entries:
        print(f"❌ Error: Could not parse XML for sample #{idx + 1}")
        return

    entry = feed.entries[0]

    # 2. Parse Entry
    raw_post: RawPost | None

    if "twitter.com" in entry.link or "x.com" in entry.link:
        from services.twitter_rss import TwitterRSSSource

        twitter_source = TwitterRSSSource(source_id=idx, twitter_username="test_user")
        raw_post = twitter_source._parse_entry(entry, datetime.now(), str(idx))
    else:
        telegram_source = TelegramRSSSource(channel_username="test_channel")
        raw_post = telegram_source._parse_entry(entry)

    if raw_post is None:
        print(f"❌ Error: Could not parse entry for sample #{idx + 1}")
        return

    # 3. Analyze Content
    ad_scorer = AdScorer()
    meme_scorer = MemeScorer()

    has_image = any(m.type == "image" for m in raw_post.media)
    photo_count = sum(1 for m in raw_post.media if m.type == "image")

    ad_result = ad_scorer.score(raw_post.text, source_username=raw_post.channel)
    meme_result = meme_scorer.score(
        raw_post.text, has_image=has_image, photo_count=photo_count, historical_meme_ratio=0.0
    )

    # --- PRINT ANALYSIS ---
    print(f"Post ID: {raw_post.post_id}")
    print(f"Summary: {raw_post.text[:60]}...")

    print("\n🧠 SCORING:")
    print(f"   Ad Score: {ad_result.total_score:.2f} ({ad_result.verdict.upper()})")
    print(f"   Ad Reasons: {', '.join(ad_result.reasons) if ad_result.reasons else '-'}")

    if ad_result.total_score > 0:
        print("\n   📈 CALCULATION BREAKDOWN:")
        score_parts = []

        # 1. Keywords
        score_kw = ad_result.component_scores.get("keywords", 0)
        w_kw = config.ad_detection.scorer.weights.keywords
        if score_kw > 0:
            part = score_kw * w_kw
            score_parts.append(part)

            # Detailed keywords split
            s_count = m_count = w_count = 0
            for r in ad_result.reasons:
                if r.startswith("strong_keywords_"):
                    s_count = int(r.split("_")[-1])
                elif r.startswith("medium_keywords_"):
                    m_count = int(r.split("_")[-1])
                elif r.startswith("weak_keywords_"):
                    w_count = int(r.split("_")[-1])

            kw_math = " + ".join(
                filter(
                    None,
                    [
                        f"(0.8 * {s_count})" if s_count else None,
                        f"(0.4 * {m_count})" if m_count else None,
                        f"(0.2 * {w_count})" if w_count else None,
                    ],
                )
            )
            print(f"      - Keywords: [{kw_math} = {score_kw:.2f}] * weight({w_kw}) = {part:.3f}")

        # 2. Patterns
        patterns_found = [
            r
            for r in ad_result.reasons
            if any(p in r for p in config.ad_detection.scorer.pattern_weights.model_dump())
        ]
        if patterns_found:
            print(
                f"      - Patterns (W1={config.ad_detection.scorer.weights.w1}, W2={config.ad_detection.scorer.weights.w2}):"
            )
            for reason in patterns_found:
                if "_" in reason:
                    name, count_str = reason.rsplit("_", 1)
                    count = int(count_str)
                    p_w = float(getattr(config.ad_detection.scorer.pattern_weights, name))
                    c = 0.5
                    freq_score = 1.0 - math.exp(-c * count)
                    p_score = (
                        config.ad_detection.scorer.weights.w1
                        + freq_score * config.ad_detection.scorer.weights.w2
                    ) * p_w
                    score_parts.append(p_score)
                    print(
                        f"         • {name} (x{count}): (diversity({config.ad_detection.scorer.weights.w1}) + exp_decay({count}, c={c})[{freq_score:.3f}]*freq({config.ad_detection.scorer.weights.w2})) * weight({p_w}) = {p_score:.3f}"
                    )

        # 3. Links
        score_l = ad_result.component_scores.get("links", 0)
        w_l = config.ad_detection.scorer.weights.links
        if score_l > 0:
            part = score_l * w_l
            score_parts.append(part)
            print(f"      - Links: {score_l:.2f} * weight({w_l}) = {part:.3f}")

        # 4. Emoji/Caps
        score_e = ad_result.component_scores.get("emoji_ratio", 0)
        w_e = config.ad_detection.scorer.weights.emoji_ratio
        if score_e > 0:
            part = score_e * w_e
            score_parts.append(part)
            print(f"      - Emoji: {score_e:.2f} * weight({w_e}) = {part:.3f}")

        score_c = ad_result.component_scores.get("caps_ratio", 0)
        w_c = config.ad_detection.scorer.weights.caps_ratio
        if score_c > 0:
            part = score_c * w_c
            score_parts.append(part)

            # Reconstruct CAPS math from reasons
            c_components = []
            if "high_caps_ratio" in ad_result.reasons:
                c_components.append("0.4(ratio)")
            elif "medium_caps_ratio" in ad_result.reasons:
                c_components.append("0.2(ratio)")

            if "caps_words" in ad_result.reasons:
                c_components.append("0.3(words)")

            if "long_caps_run" in ad_result.reasons:
                c_components.append("0.4(runs)")
            elif "caps_run" in ad_result.reasons:
                c_components.append("0.2(runs)")

            c_math = " + ".join(c_components) if c_components else "0.0"
            if "caps_with_cta" in ad_result.reasons:
                c_math = f"({c_math}) * 1.2(cta)"
            if "caps_with_link" in ad_result.reasons:
                c_math = f"({c_math}) * 1.2(link)"

            print(f"      - Caps: [{c_math} = {score_c:.2f}] * weight({w_c}) = {part:.3f}")

        # 5. Boosts
        if "cta_link_boost" in ad_result.reasons:
            score_parts.append(config.ad_detection.scorer.boosts.cta_link)
            print(f"      - Boost: +{config.ad_detection.scorer.boosts.cta_link} (CTA + Link)")

        # 6. Summation
        if score_parts:
            sum_str = " + ".join([f"{p:.3f}" for p in score_parts])
            total_raw = sum(score_parts)

            # Length Penalty
            score_penalty = ad_result.component_scores.get("length_penalty", 0)
            if score_penalty > 0:
                print(f"      - Length Penalty: -{score_penalty:.3f}")
                total_raw -= score_penalty

            # Implementation of hard boost logic in display
            if "hard_signal_boost" in ad_result.reasons:
                print(
                    f"      - Hard Boost: score set to {config.ad_detection.scorer.boosts.hard_signal_min_score} (Legal marker)"
                )
                print(
                    f"      - Final: MAX({sum_str}, {config.ad_detection.scorer.boosts.hard_signal_min_score}) = {ad_result.total_score:.2f}"
                )
            else:
                print(
                    f"      - Final: {sum_str} - {score_penalty:.3f} = {total_raw:.3f} (rounded to {ad_result.total_score:.2f})"
                )

    if ad_result.details:
        print("   🔍 AD DETAILS (Evidence):")
        kw = ad_result.details.get("keywords", [])
        if kw:
            print(f"      - Keywords: {', '.join(kw)}")

        pt = ad_result.details.get("patterns", [])
        if pt:
            print("      - Patterns:")
            for p in pt:
                print(f"         • {p}")

        lks = ad_result.details.get("links", [])
        if lks:
            print(f"      - Filtered Links: {', '.join(lks)}")

    print(f"   Meme Score: {meme_result.total_score:.2f}")
    print(f"   Meme Reasons: {', '.join(meme_result.reasons) if meme_result.reasons else '-'}")

    # 4. Prepare Telegram Message
    delivery = PostDeliveryService()

    source_info = SourceInfo(
        id=idx + 1,
        source_id=idx + 1,
        title=f"Sample Channel #{idx + 1}",
        username="test_channel",
        is_active=True,
        priority=1.0,
    )

    @dataclass
    class DummyMessage:
        id: int
        spam_score: float
        meme_score: float
        content_type: str
        extra_data: dict[str, Any]

    mock_db_msg = DummyMessage(
        id=idx + 1000,
        spam_score=ad_result.total_score,
        meme_score=meme_result.total_score,
        content_type=ad_result.verdict,
        extra_data={
            "ad_reasons": ad_result.reasons,
            "meme_reasons": meme_result.reasons,
        },
    )

    final_text, is_truncated, is_short_video, _ = await delivery._prepare_content(
        raw_post=raw_post,
        source_info=source_info,
        interest_level="🔘 Neutral",
        db_message=cast(Message, mock_db_msg),
    )

    print("\n" + "." * 15 + " TELEGRAM PREVIEW " + "." * 15)
    print(final_text)
    if is_truncated:
        print("... (TRUNCATED) ...")
    print("." * 48)


async def main() -> None:
    print("🚀 Starting Extended RSS Post Simulation Suite...")
    print("-" * 70)

    for i, xml in enumerate(XML_SAMPLES):
        await run_simulation(xml, i)

    print("\n✅ Simulation complete.")


if __name__ == "__main__":
    asyncio.run(main())
