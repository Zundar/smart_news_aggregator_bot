"""
Ad/Spam scoring logic.

Pure calculation class - no business decisions.
Returns score and reasons, threshold comparison happens in Service layer.

Usage:
    from ml.scoring import AdScorer
    from core.config import config

    scorer = AdScorer(config.ad_detection.scorer.weights.model_dump(exclude={"length_penalty"}))
    result = scorer.score("Check out this AMAZING deal!!! 🔥🔥🔥")
    # result = {"total_score": 0.75, "reasons": ["high_emoji_ratio", "caps_abuse"]}
"""

import math
import re
from dataclasses import dataclass

from core.config import config


@dataclass
class ScoringResult:
    """Result of spam/ad scoring."""

    total_score: float
    verdict: str  # hard promo, promo, not promo
    reasons: list[str]
    component_scores: dict[str, float]
    details: dict[str, list[str]] | None = (
        None  # Specific evidence: {"keywords": ["crypto", "invest"], "patterns": ["bank_pattern_1"]}
    )


@dataclass
class MemeResult:
    """Result of meme scoring."""

    total_score: float
    reasons: list[str]


class MemeScorer:
    """
    Calculates meme score based on heuristics.
    """

    def __init__(self) -> None:
        self.config = config.meme_detection
        # Pre-compile regex patterns for performance
        self.emoji_pattern = re.compile(
            r"[\U0001F300-\U0001F9FF\U0001FA00-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]",
            re.UNICODE,
        )

    def score(
        self,
        text: str,
        has_image: bool = False,
        photo_count: int = 0,
        historical_meme_ratio: float = 0.0,
    ) -> MemeResult:
        score = 0.0
        reasons = []
        text_len = len(text or "")

        # 1. Has image
        if has_image:
            score += self.config.weights.has_image
            reasons.append("has_image")

        # 2. Short text
        if text_len < 20:
            score += self.config.weights.very_short_text
            reasons.append("very_short_text")
        elif text_len < 80:
            score += self.config.weights.short_text
            reasons.append("short_text")

        # 3. No links
        if not re.search(r"https?://\S+|t\.me/\S+|@\w+", text):
            score += self.config.weights.no_links
            reasons.append("no_links")

        # 4. High emoji density
        emojis = self.emoji_pattern.findall(text)
        if emojis and text_len > 0 and (len(emojis) / text_len) > 0.15:
            score += self.config.weights.high_emoji
            reasons.append("high_emoji_density")

        # 5. No punctuation
        if text_len > 5 and not re.search(r"[.!?,,,;:-]", text):
            score += self.config.weights.no_punctuation
            reasons.append("no_punctuation")

        # 6. Channel context
        if historical_meme_ratio > 0.5:
            score += self.config.weights.channel_context
            reasons.append("meme_channel_context")

        # 7. Few meaningful tokens
        # meaningful = > 3 chars
        words = re.findall(r"\w+", text)
        meaningful_words = [w for w in words if len(w) > 3]
        if len(meaningful_words) < 4 and text_len > 0:
            score += self.config.weights.few_tokens
            reasons.append("few_meaningful_tokens")

        # 8. Meme keywords
        text_lower = (text or "").lower()
        if any(kw in text_lower for kw in self.config.keywords):
            score += self.config.boosts.keywords
            reasons.append("meme_keywords")

        # 9. Album/Multi-image (often a meme collection)
        if photo_count > 1:
            score += self.config.boosts.album
            reasons.append("is_album")

        return MemeResult(total_score=min(score, 1.0), reasons=reasons)


class ContentClassifier:
    """
    Classifies content into Hard Promo, Promo, Meme, Longread, or Text.
    """

    @staticmethod
    def classify(text: str, promo_score: float, meme_score: float, has_image: bool = False) -> str:
        # 1. Promo (AdScorer decision)
        if promo_score >= 0.8:
            return "hard promo"
        if promo_score >= config.ad_detection.spam_threshold:
            return "promo"

        # 2. Meme
        if meme_score >= config.meme_detection.threshold:
            return "meme"

        # 3. Longread
        text_len = len(text or "")
        # Check for structure: sentences, paragraphs
        has_structure = "\n\n" in text or text.count("\n") > 3
        if text_len >= config.content.longread_threshold and has_structure:
            return "longread"

        # 4. Text (default)
        return "text"


class AdScorer:
    """
    Calculates spam/advertising score for text content using a formal weighted model.
    """

    # Hard signal boost keywords (legal markers)
    HARD_SIGNAL_BOOST = {
        "erid:",
        "рекламодатель",
        "инн ",
        "маркировка",
        "#реклама",
        "#промо",
        "#намприслали",
    }

    # Keyword categories
    KEYWORDS_STRONG = {
        "казино",
        "букмекер",
        "кредит",
        "займ",
        "каппер",
        "договорн",
        "casino",
        "betting",
        "gambling",
        "loan",
        "credit",
        "giveaway",
        "#реклама",
        "#промо",
        "#партнерский",
        "#размещение",
        "promo",
        "роснефть",
        "alfa_tops",
        "sponsored",
    } | HARD_SIGNAL_BOOST

    KEYWORDS_MEDIUM = {
        "скидк",
        "акция",
        "промокод",
        "бесплатни",
        "заработок",
        "прибыль",
        "инвестиц",
        "криптовалют",
        "розыгрыш",
        "конкурс",
        "голосование",
        "озон",
        "вайлдберриз",
        "купить",
        "находка",
        "яндекс маркет",
        "я.маркет",
        "yandex market",
        "market.yandex",
        "24/7",
        "discount",
        "sale",
        "offer",
        "free",
        "earn",
        "income",
        "profit",
        "crypto",
        "wildberries",
        "ozon",
        "wb",
        "кешбэк",
        "профессионалы",
        "giveaway",
        "contest",
        "winner",
        "prize",
        "банк",
        "vk",
    }

    KEYWORDS_WEAK = {
        "подписывайся",
        "подпишись",
        "переходи",
        "жми",
        "успей",
        "только сегодня",
        "алиса",
        "ограниченно",
        "заказать",
        "товар",
        "сюда",
        "ссылке",
        "участвовать",
        "участвуй",
        "выиграть",
        "победитель",
        "итоги",
        "результаты",
        "приз",
        "реклама",
        "subscribe",
        "click",
        "hurry",
        "limited",
        "participate",
        "join",
        "enter",
        "регистрируй",
        "подписаться",
    }

    # Patterns (excluding hard legal markers which are handled in boost)
    AD_PATTERNS = {
        "emoji_spam": re.compile(r"[🔥💰💵🤑💸🎁🎉✅❗️⚡️]{2,}", re.UNICODE),
        "url": re.compile(r"https?://\S+", re.IGNORECASE),
        "mention": re.compile(r"@\w+", re.UNICODE),
        "telegram_link": re.compile(r"t\.me/\S+", re.IGNORECASE),
        "discount_pattern": re.compile(r"\d+\s*%\s*(скидк|off|discount)", re.IGNORECASE),
        "cta_pattern": re.compile(
            r"(жми|нажми|переходи|подпишись|подписывайся|участвуй|участвовать|прожми|пройди|прожать|зарабатывай|регистрируйся)\s+(?:на\s+(?:наш\s+)?канал|сюда|по\s+ссылке|здесь|под\s+постом|под\s+этим\s+постом|скорее|быстрее|сейчас|(?:\w+\s+)?тест|легко)",
            re.IGNORECASE,
        ),
        "price_pattern": re.compile(r"(от|до|всего)\s*\d+\s*(руб|₽|\$|€)", re.IGNORECASE),
        "bank_pattern": re.compile(
            r"\b("
            r"сбер(банк|инвестиц(ии|ия))?|"
            r"втб|"
            r"банк|"
            r"альфа[\s-]?банк|"
            r"точка[\s-]?банк|"
            r"т[\s-]?банк|"
            r"t[\s-]?банк|"
            r"t[\s-]?bank|"
            r"тинькофф|tinkoff|"
            r"газпромбанк|"
            r"росбанк|"
            r"райффайзен(банк)?|"
            r"открыти(е|я)|"
            r"промсвязьбанк|псб|"
            r"совкомбанк|"
            r"рсхб|россельхозбанк|"
            r"мкб|московск(ий|ого)\s+кредитн(ый|ого)\s+банк|"
            r"юникредит(банк)?|"
            r"хоум\s*кредит|"
            r"ренессанс\s*кредит|"
            r"почта\s*банк|"
            r"мтс|"
            r"озон[\s-]?банк|"
            r"яндекс|"
            r"вконтакт"
            r")"
            r"(а|у|ом|е|ы|и|ов|ам|ами)?"
            r"\b",
            re.IGNORECASE,
        ),
        "giveaway_pattern": re.compile(
            r"\b("
            r"подар(о|а|у|ом|ы)?к(и|ов)?|"
            r"кэшбэк(о|а|у|ом|ы)?|"
            r"бесплатн(о|ый|ая|ые)?|"
            r"доход|"
            r"розыгрыш(а|е|у|ем|и)?|"
            r"подписк(а|е|у|ем|и)?|"
            r"разыгрыва(ем|ют|й|ли)?|"
            r"разыграт(ь|ься|ем|ют)?|"
            r"приз(ы|а|ов)?|"
            r"выигра(й|йте|л|ли|ешь|ет|ют)?|"
            r"выигрыш(а|и|ей)?|"
            r"побед(а|ы|е|ителю|ителям)?|"
            r"конкурс(а|е|у|ом|ы)?|"
            r"лотере(я|и|е|ю)?|"
            r"акци(я|и|ю|ей)?|"
            r"бесплатн(о|ый|ая|ые)?|"
            r"халяв(а|ы|у)?|"
            r"дар(и|им|ю|ят)?|"
            r"даром|"
            r"give\s*away|giveaway|"
            r"free\s*gift|"
            r"win\s*(a|the)?\s*prize|"
            r"bonus(ы|ов)?|"
            r"бонус(ы|ов|ом|ами)?"
            r")"
            r"(а|у|ом|е|ы|и|ов|ам|ами)?"
            r"\b",
            re.IGNORECASE,
        ),
        "retail_pattern": re.compile(
            r"\b("
            r"золот(ое|ого|ом)?\s*яблок(о|а)?|"
            r"пят(е|ё)рочк(а|и|е|у|ой)?|5\s*ка|"
            r"перекрест(о|ё)к(а|е|у|ом)?|"
            r"магнит(а|е|у|ом|ы)?|"
            r"лента(а|е|у|ой|ы)?|"
            r"ашан(а|е|у|ом)?|"
            r"дикси(я)?|"
            r"вкусвилл(а|е|у|ом)?|"
            r"metro|метро\s*кэш\s*энд\s*кэрри|"
            r"окей|о['’]кей|"
            r"fix\s*price|фикс\s*прайс(а)?|"
            r"красн(ое|ого)\s*&?\s*бел(ое|ого)|"
            r"бристол(ь)?|"
            r"светофор(а|е|у|ом)?|"
            r"верный|"
            r"самокат(а|е|у|ом)?|"
            r"яндекс\s*лавк(а|и|е|у)?|"
            r"озон\s*(фреш|fresh)?|"
            r"wildberries|вайлдберриз(а)?|"
            r"вкусно\s*[—\-]?\s*и\s*точк(а|е|ой|у)?"
            r")"
            r"(а|у|ом|е|ы|и|ов|ам|ами)?"
            r"\b",
            re.IGNORECASE,
        ),
    }

    def __init__(self, weights: dict[str, float] | None = None):
        self.weights = weights or config.ad_detection.scorer.weights.model_dump(
            exclude={"length_penalty"}
        )
        self.pattern_weights = config.ad_detection.scorer.pattern_weights.model_dump()
        # Pre-compile regex patterns for performance
        self.emoji_pattern = re.compile(
            r"[\U0001F300-\U0001F9FF\U0001FA00-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]", re.UNICODE
        )

    def _get_keywords_score(self, text_lower: str) -> tuple[float, list[str], list[str]]:
        """1.2 Keywords - weighted sum with reasonable cap"""
        found_strong = [kw for kw in self.KEYWORDS_STRONG if kw in text_lower]
        found_medium = [kw for kw in self.KEYWORDS_MEDIUM if kw in text_lower]
        found_weak = [kw for kw in self.KEYWORDS_WEAK if kw in text_lower]

        score = (0.8 * len(found_strong)) + (0.4 * len(found_medium)) + (0.2 * len(found_weak))

        reasons = []
        if found_strong:
            reasons.append(f"strong_keywords_{len(found_strong)}")
        if found_medium:
            reasons.append(f"medium_keywords_{len(found_medium)}")
        if found_weak:
            reasons.append(f"weak_keywords_{len(found_weak)}")

        return min(3.0, score), reasons, found_strong + found_medium + found_weak

    def _get_patterns_score(
        self, text: str, source_username: str | None = None
    ) -> tuple[float, list[str], bool, bool, list[str]]:
        """
        1.1 Patterns - Advanced scoring with frequency + diversity.
        Now calculates score for each pattern individually then multiplies by pattern weight.
        Formula: (1 * W1 + frequency_score(count) * W2) * pattern_weight
        frequency_score(x) = 1 - exp(-c * x), where c=0.5
        """
        matches_log = []
        pattern_details = []
        has_link = False
        has_cta = False

        total_score = 0.0

        # Parameters from config; per-key fallbacks serve only partial injected dicts.
        w1 = self.weights.get("w1", 0.4)
        w2 = self.weights.get("w2", 0.15)
        pattern_weights = self.pattern_weights

        for name, pattern in self.AD_PATTERNS.items():
            found_count = 0

            for match in pattern.finditer(text):
                # Filter self-references
                if name in ("telegram_link", "mention") and source_username:
                    matched_text = match.group(0).lower()
                    if source_username.lower() in matched_text:
                        continue

                found_count += 1
                pattern_details.append(f"{name}: {match.group(0)}")

                # Validation flags
                if name in ("url", "telegram_link"):
                    has_link = True
                elif name == "cta_pattern":
                    has_cta = True

            if found_count > 0:
                # Calculate individual pattern score
                # Formula: Diversity (1 * w1) + Exponential Decay Frequency (decay(count) * w2)
                # decay(x) = 1 - e^(-0.5 * x)
                c = 0.5
                freq_score = 1.0 - math.exp(-c * found_count)
                p_score = (1.0 * w1) + (freq_score * w2)

                # Apply pattern weight
                weight = pattern_weights[name]
                weighted_p_score = p_score * weight

                total_score += weighted_p_score

                # Log format: pattern_name_count (e.g. bank_pattern_3)
                matches_log.append(f"{name}_{found_count}")

        # Cap at 5.0 (extended from 3.0 to allow for multiple heavy patterns)
        score = min(5.0, total_score)

        return score, matches_log, has_link, has_cta, pattern_details

    def _get_emoji_score(self, text: str, has_link: bool, has_cta: bool) -> float:
        """1.4 Emoji Ratio"""
        if not (has_link or has_cta):
            return 0.0

        emojis = self.emoji_pattern.findall(text)
        text_length = len(text) or 1
        ratio = len(emojis) / text_length

        if ratio > 0.25:
            return 1.0
        elif ratio > 0.15:
            return 0.5
        else:
            return 0.0

    def _get_caps_score(self, text: str, has_cta: bool, has_link: bool) -> tuple[float, list[str]]:
        """1.5 CAPS Ratio - составной сигнал"""
        score = 0.0
        reasons = []

        # 2.1 CAPS_RATIO (глобальный тон)
        letters = [c for c in text if c.isalpha()]
        if len(letters) >= 10:  # Минимальная длина текста: ≥ 10 букв
            caps_count = sum(1 for c in letters if c.isupper())
            ratio = caps_count / len(letters)

            if ratio > 0.40:
                score += 0.4
                reasons.append("high_caps_ratio")
            elif ratio > 0.25:
                score += 0.2
                reasons.append("medium_caps_ratio")

        # 2.2 CAPS_TOKEN_RATIO (маркетинговый стиль)
        tokens = re.findall(r"\b\w+\b", text)
        if tokens:
            meaningful_tokens = [t for t in tokens if len(t) >= 3]
            caps_tokens = [t for t in meaningful_tokens if t.isupper()]
            caps_token_ratio = len(caps_tokens) / max(len(meaningful_tokens), 1)

            if caps_token_ratio > 0.30:
                score += 0.3
                reasons.append("caps_words")

        # 2.3 CAPS_RUN_MAX (крик)
        caps_runs = re.findall(r"[A-ZА-ЯЁ]{4,}", text)
        if caps_runs:
            max_run_length = max(len(run) for run in caps_runs)

            if max_run_length >= 10:
                score += 0.4
                reasons.append("long_caps_run")
            elif max_run_length >= 6:
                score += 0.2
                reasons.append("caps_run")

        # 3. Контекстная амплификация
        if score > 0:
            if has_cta:
                score *= 1.2
                reasons.append("caps_with_cta")
            if has_link:
                score *= 1.2
                reasons.append("caps_with_link")

        # 4. Ограничения
        final_score = min(score, 1.0)

        # Deduplicate reasons for explainability
        reasons = list(dict.fromkeys(reasons))

        return final_score, reasons

    def score(self, text: str, source_username: str | None = None) -> ScoringResult:
        if not text or not text.strip():
            return ScoringResult(0.0, "not promo", [], {})

        text_lower = text.lower()
        reasons = []

        # 1. Component Scoring
        score_keywords, kw_reasons, kw_details = self._get_keywords_score(text_lower)
        reasons.extend(kw_reasons)

        score_patterns, pattern_matches, has_link, has_cta, pattern_details = (
            self._get_patterns_score(text, source_username)
        )
        reasons.extend(pattern_matches)

        score_emoji = self._get_emoji_score(text, has_link, has_cta)
        if score_emoji > 0:
            reasons.append("emoji_abuse")

        score_caps, caps_reasons = self._get_caps_score(text, has_cta, has_link)
        reasons.extend(caps_reasons)

        component_scores = {
            "keywords": score_keywords,
            "patterns": score_patterns,
            "emoji_ratio": score_emoji,
            "caps_ratio": score_caps,
        }

        # 2. Base Weighted Scoring using config weights
        # Links are now part of score_patterns
        score_base = (
            self.weights.get("keywords", 0.25) * score_keywords
            + score_patterns
            + self.weights.get("emoji_ratio", 0.10) * score_emoji
            + self.weights.get("caps_ratio", 0.10) * score_caps
        )

        # 3. CTA + Link Boost
        if has_cta and has_link:
            score_base = min(1.0, score_base + config.ad_detection.scorer.boosts.cta_link)
            reasons.append("cta_link_boost")

        # 4. Hard Signal Boost
        has_hard_signal = any(kw in text_lower for kw in self.HARD_SIGNAL_BOOST)
        if has_hard_signal:
            score_final = max(score_base, config.ad_detection.scorer.boosts.hard_signal_min_score)
            reasons.append("hard_signal_boost")
        else:
            score_final = score_base

        # 6. Length Penalty
        text_len = len(text)
        min_len = config.ad_detection.scorer.length.min
        max_len = config.ad_detection.scorer.length.max

        if text_len > min_len:
            # Normalized penalty from 0 to 1
            raw_penalty = min(max((text_len - min_len) / (max_len - min_len), 0.0), 1.0)
            final_penalty = raw_penalty * config.ad_detection.scorer.weights.length_penalty

            if final_penalty > 0:
                score_final = max(0.0, score_final - final_penalty)
                reasons.append(f"length_penalty_{final_penalty:.2f}")
                component_scores["length_penalty"] = final_penalty

        # 7. Normalize to 0-1 range with simple capping
        normalized_score = min(1.0, score_final)

        # 7. Classification (use normalized score)
        if normalized_score >= 0.8:
            verdict = "hard promo"
        elif normalized_score >= config.ad_detection.spam_threshold:
            verdict = "promo"
        else:
            verdict = "not promo"

        return ScoringResult(
            total_score=round(normalized_score, 2),
            verdict=verdict,
            reasons=reasons,
            component_scores=component_scores,
            details={
                "keywords": kw_details,
                "patterns": pattern_details,
                "links": [
                    p.split(": ", 1)[1]
                    for p in pattern_details
                    if p.startswith(("url: ", "telegram_link: ", "mention: "))
                ],
            },
        )


__all__ = ["AdScorer", "ScoringResult"]
