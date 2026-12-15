"""Required typed configuration loaded from root YAML and explicit credentials only."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from dotenv import dotenv_values
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_serializer,
    field_validator,
    model_validator,
)

from core.exceptions import ConfigError as ConfigError


class ConfigModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, hide_input_in_errors=True, allow_inf_nan=False
    )


class AppConfig(ConfigModel):
    base_dir: Path
    logs_dir: Path
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    log_file_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    log_rotation: str

    @field_validator("base_dir", "logs_dir", mode="before")
    @classmethod
    def parse_path(cls, value: object) -> object:
        return Path(value) if isinstance(value, str) else value


class TelegramConfig(ConfigModel):
    admin_id: int = Field(ge=0)
    caption_limit: int = Field(ge=100, le=1024)
    bot_token: SecretStr

    @field_validator("bot_token")
    @classmethod
    def require_token(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("BOT_TOKEN must not be empty")
        return value


class RssHubsConfig(ConfigModel):
    urls: list[str]


class RssTwitterConfig(ConfigModel):
    route_params: str
    query_params: str


class RssExclusionConfig(ConfigModel):
    duration: int = Field(gt=0)
    threshold: int = Field(gt=0)


class RssConfig(ConfigModel):
    polling_interval: int = Field(gt=0)
    max_polling_interval: int = Field(gt=0)
    backoff_multiplier: float = Field(gt=0)
    hubs: RssHubsConfig
    twitter: RssTwitterConfig
    exclusion: RssExclusionConfig

    @model_validator(mode="after")
    def validate_order(self) -> Self:
        if self.polling_interval > self.max_polling_interval:
            raise ValueError("polling_interval must be <= max_polling_interval")
        return self


class DatabaseConfig(ConfigModel):
    url: str = Field(repr=False, min_length=1)

    @field_serializer("url")
    def redact_url(self, value: str) -> str:
        # URLs may carry credentials in userinfo, query parameters or driver options.
        return "**********"


class ModelsConfig(ConfigModel):
    local_files_only: bool


class VectorStoreEmbeddingsConfig(ConfigModel):
    enabled: bool
    model: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    dimension: int = Field(gt=0)


class VectorStoreConfig(ConfigModel):
    persist_dir: str
    collection_name: str
    embeddings: VectorStoreEmbeddingsConfig


class AdDetectionTrainingConfig(ConfigModel):
    models_dir: str
    model_version: str
    batch_size: int = Field(gt=0)
    epochs: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    min_samples: int = Field(gt=0)
    min_text_len: int = Field(ge=0)
    uncertain_low: float = Field(ge=0, le=1)
    uncertain_high: float = Field(ge=0, le=1)
    target_recall: float = Field(ge=0, le=1)
    max_precision_drop: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_order(self) -> Self:
        if self.uncertain_low > self.uncertain_high:
            raise ValueError("uncertain_low must be <= uncertain_high")
        return self


class AdDetectionAdminButtonsConfig(ConfigModel):
    uncertainty_min: float = Field(ge=0, le=1)
    uncertainty_max: float = Field(ge=0, le=1)
    random_check_probability: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_order(self) -> Self:
        if self.uncertainty_min > self.uncertainty_max:
            raise ValueError("uncertainty_min must be <= uncertainty_max")
        return self


class AdDetectionBlockingConfig(ConfigModel):
    threshold: float = Field(ge=0)
    source: Literal["scoring", "ml"]


class AdDetectionMlConfig(ConfigModel):
    enabled: bool
    model_name: str


class AdDetectionScorerWeightsConfig(ConfigModel):
    keywords: float = Field(ge=0.0, le=1.0)
    links: float = Field(ge=0.0, le=1.0)
    emoji_ratio: float = Field(ge=0.0, le=1.0)
    caps_ratio: float = Field(ge=0.0, le=1.0)
    w1: float = Field(ge=0)
    w2: float = Field(ge=0)
    length_penalty: float = Field(ge=0)


class AdDetectionScorerBoostsConfig(ConfigModel):
    cta_link: float = Field(ge=0)
    hard_signal_min_score: float = Field(ge=0)


class AdDetectionScorerLengthConfig(ConfigModel):
    min: int = Field(gt=0)
    max: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_order(self) -> Self:
        if self.min > self.max:
            raise ValueError("min must be <= max")
        return self


class AdDetectionScorerPatternWeightsConfig(ConfigModel):
    emoji_spam: float = Field(ge=0)
    url: float = Field(ge=0)
    mention: float = Field(ge=0)
    telegram_link: float = Field(ge=0)
    discount_pattern: float = Field(ge=0)
    cta_pattern: float = Field(ge=0)
    price_pattern: float = Field(ge=0)
    bank_pattern: float = Field(ge=0)
    giveaway_pattern: float = Field(ge=0)
    retail_pattern: float = Field(ge=0)


class AdDetectionScorerConfig(ConfigModel):
    weights: AdDetectionScorerWeightsConfig
    boosts: AdDetectionScorerBoostsConfig
    length: AdDetectionScorerLengthConfig
    pattern_weights: AdDetectionScorerPatternWeightsConfig


class AdDetectionConfig(ConfigModel):
    spam_threshold: float = Field(ge=0.0, le=1.0)
    training: AdDetectionTrainingConfig
    admin_buttons: AdDetectionAdminButtonsConfig
    blocking: AdDetectionBlockingConfig
    ml: AdDetectionMlConfig
    scorer: AdDetectionScorerConfig


class MemeDetectionWeightsConfig(ConfigModel):
    has_image: float = Field(ge=0)
    very_short_text: float = Field(ge=0)
    short_text: float = Field(ge=0)
    no_links: float = Field(ge=0)
    high_emoji: float = Field(ge=0)
    no_punctuation: float = Field(ge=0)
    channel_context: float = Field(ge=0)
    few_tokens: float = Field(ge=0)


class MemeDetectionBoostsConfig(ConfigModel):
    keywords: float = Field(ge=0)
    album: float = Field(ge=0)


class MemeDetectionConfig(ConfigModel):
    threshold: float = Field(ge=0, le=1)
    keywords: list[str]
    weights: MemeDetectionWeightsConfig
    boosts: MemeDetectionBoostsConfig


class ContentConfig(ConfigModel):
    min_text_length: int = Field(ge=0)
    non_russian_filter_min_length: int = Field(ge=0)
    longread_threshold: int = Field(gt=0)


class RecommendationsInterestConfig(ConfigModel):
    max_user_avoidances: int = Field(gt=0)
    positive_top_k: int = Field(gt=0)
    negative_top_k: int = Field(gt=0)
    negative_penalty_weight: float = Field(ge=0)
    avoidance_duplicate_threshold: float = Field(ge=0, le=1)
    preference_duplicate_threshold: float = Field(ge=0, le=1)
    negative_warning_threshold: float = Field(ge=0, le=1)


class RecommendationsConfig(ConfigModel):
    min_preference_length: int = Field(ge=0)
    similarity_threshold: float = Field(ge=0.0, le=1.0)
    max_user_vectors: int = Field(ge=1, le=1000)
    interest: RecommendationsInterestConfig


class DeliveryDiagnosticsShowConfig(ConfigModel):
    ad_score: bool
    meme_score: bool
    ml_ad_probability: bool
    content_type: bool
    match: bool
    duplicate: bool
    scoring_reasons: bool


class DeliveryDiagnosticsConfig(ConfigModel):
    enabled: bool
    show: DeliveryDiagnosticsShowConfig


class DeliveryUiConfig(ConfigModel):
    original_link: bool
    media_status: bool


class DeliveryConfig(ConfigModel):
    rich_message_mode: Literal["off", "on"]
    notification_delay: float = Field(ge=0.1, le=10.0)
    flood_control_buffer: int = Field(ge=0, le=300)
    diagnostics: DeliveryDiagnosticsConfig
    ui: DeliveryUiConfig


class CommandsAnalyzeConfig(ConfigModel):
    scoring_reasons: bool


class CommandsConfig(ConfigModel):
    analyze: CommandsAnalyzeConfig


class MediaConfig(ConfigModel):
    max_photo_size_mb: float = Field(ge=0.1, le=50.0)
    save_to_db: bool
    overlay_font_size: int = Field(ge=8, le=52)
    overlay_y_offset: int = Field(ge=10, le=100)


class DuplicatesConfig(ConfigModel):
    enabled: bool
    threshold: float = Field(ge=0, le=1)
    lookback_days: int = Field(gt=0)


class Config(ConfigModel):
    app: AppConfig
    telegram: TelegramConfig
    rss: RssConfig
    database: DatabaseConfig
    vector_store: VectorStoreConfig
    models: ModelsConfig
    ad_detection: AdDetectionConfig
    meme_detection: MemeDetectionConfig
    content: ContentConfig
    recommendations: RecommendationsConfig
    delivery: DeliveryConfig
    commands: CommandsConfig
    media: MediaConfig
    duplicates: DuplicatesConfig


def reject_yaml_secrets(value: object) -> None:
    """Reject credential-shaped keys and credentials embedded in URLs, recursively."""
    import re
    from urllib.parse import urlsplit

    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(key, str) and re.search(
                r"(?:^|_)(?:token|api_key|secret|password|private_key)(?:$|_)", key.lower()
            ):
                raise ConfigError("config.yaml must not contain secret fields; use .env")
            reject_yaml_secrets(child)
    elif isinstance(value, list):
        for child in value:
            reject_yaml_secrets(child)
    elif isinstance(value, str) and "://" in value:
        try:
            parsed = urlsplit(value)
            if parsed.username is not None or parsed.password is not None:
                raise ConfigError("config.yaml must not contain URL credentials; use .env")
        except ValueError:
            raise ConfigError("Invalid URL in config.yaml") from None


class UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML construction that rejects duplicate keys, including merge keys."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        # flatten_mapping removes merge-key nodes, so check those before expansion.
        merge_seen = False
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                if merge_seen:
                    raise ConfigError(
                        f"Duplicate YAML mapping key at line {key_node.start_mark.line + 1}"
                    )
                merge_seen = True
        self.flatten_mapping(node)
        keys: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                if key in keys:
                    raise ConfigError(
                        f"Duplicate YAML mapping key at line {key_node.start_mark.line + 1}"
                    )
                keys.add(key)
            except TypeError:
                raise ConfigError("Invalid YAML mapping key") from None
        return super().construct_mapping(node, deep=deep)


def load_config(
    config_path: Path | None = None,
    *,
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Config:
    """Load YAML, then overlay only BOT_TOKEN and optional credential DATABASE_URL.

    SMART_NEWS_CONFIG_PATH selects a YAML file. Relative paths are repository-relative.
    Passing an empty environ and a nonexistent env_file isolates tests from secrets.
    """
    root = Path(__file__).resolve().parent.parent
    try:
        dotenv = dotenv_values(
            env_file if env_file is not None else root / ".env", interpolate=False
        )
    except (OSError, UnicodeError):
        raise ConfigError("Cannot read credential .env file") from None
    environment = os.environ if environ is None else environ
    config_location = environment.get("SMART_NEWS_CONFIG_PATH") or dotenv.get(
        "SMART_NEWS_CONFIG_PATH"
    )
    path = config_path if config_path is not None else root / (config_location or "config.yaml")
    try:
        with path.open(encoding="utf-8") as stream:
            data = yaml.load(stream, Loader=UniqueKeyLoader)
    except FileNotFoundError:
        raise ConfigError("Required config.yaml is missing") from None
    except (OSError, UnicodeError):
        raise ConfigError("Cannot read config.yaml") from None
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise ConfigError(f"Malformed config.yaml{location}") from None
    if not isinstance(data, dict):
        raise ConfigError("config.yaml must contain a mapping")
    reject_yaml_secrets(data)

    token = environment.get("BOT_TOKEN", dotenv.get("BOT_TOKEN"))
    if not isinstance(token, str) or not token.strip():
        raise ConfigError("Required secret BOT_TOKEN is missing or empty")
    # Do not repair missing/wrong YAML sections while applying credentials.
    if isinstance(data.get("telegram"), dict):
        data["telegram"]["bot_token"] = SecretStr(token)
    try:
        loaded = Config.model_validate(data)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['type']}"
            for error in exc.errors(include_input=False, include_context=False, include_url=False)
        )
        raise ConfigError(f"Invalid config.yaml: {details}") from None
    database_url = environment.get("DATABASE_URL", dotenv.get("DATABASE_URL"))
    if database_url is not None:
        if not database_url.strip():
            raise ConfigError("Credential DATABASE_URL override must not be empty")
        loaded.database.url = database_url
    if not loaded.app.base_dir.is_absolute():
        loaded.app.base_dir = (root / loaded.app.base_dir).resolve()
    return loaded


config = load_config()
