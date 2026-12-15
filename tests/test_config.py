"""Typed configuration ownership, validation and migration invariants."""

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, SecretStr, ValidationError

from core.config import Config, ConfigError, config, load_config, reject_yaml_secrets

ROOT = Path(__file__).resolve().parents[1]


def yaml_data() -> dict[str, Any]:
    with (ROOT / "config.yaml").open() as stream:
        data = yaml.safe_load(stream)
    assert isinstance(data, dict)
    return data


def load_test_config(tmp_path: Path, data: dict[str, Any]) -> Config:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config(path, env_file=tmp_path / "absent.env", environ={"BOT_TOKEN": "123:test"})


def test_root_yaml_loads_without_python_defaults(tmp_path: Path) -> None:
    loaded = load_config(env_file=tmp_path / "absent.env", environ={"BOT_TOKEN": "123:test"})
    assert loaded.rss.polling_interval == yaml_data()["rss"]["polling_interval"]
    assert loaded.telegram.bot_token.get_secret_value() == "123:test"
    assert loaded.app.base_dir == ROOT
    reject_yaml_secrets(yaml_data())

    def required_fields(model: BaseModel) -> None:
        for name, field in type(model).model_fields.items():
            assert field.is_required(), name
            child = getattr(model, name)
            if isinstance(child, BaseModel):
                required_fields(child)

    required_fields(loaded)


def test_external_yaml_selection(tmp_path: Path) -> None:
    private_yaml = tmp_path / "deployment.yaml"
    data = yaml_data()
    data["telegram"]["admin_id"] = 123
    private_yaml.write_text(yaml.safe_dump(data), encoding="utf-8")
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        f"SMART_NEWS_CONFIG_PATH={private_yaml}\nBOT_TOKEN=123:test\n",
        encoding="utf-8",
    )

    assert load_config(env_file=dotenv, environ={}).telegram.admin_id == 123
    loaded = load_config(env_file=dotenv, environ={"SMART_NEWS_CONFIG_PATH": ""})
    assert loaded.telegram.admin_id == 123
    assert load_config(ROOT / "config.yaml", env_file=dotenv, environ={}).telegram.admin_id == 0
    with pytest.raises(ConfigError, match="missing"):
        load_config(
            env_file=dotenv, environ={"SMART_NEWS_CONFIG_PATH": str(tmp_path / "missing.yaml")}
        )


def test_each_yaml_key_is_required_and_each_section_forbids_typos(tmp_path: Path) -> None:
    original = yaml_data()

    def check_section(section: dict[str, Any], path: tuple[str, ...]) -> None:
        for key, value in section.items():
            data = yaml_data()
            target = data
            for part in path:
                target = target[part]
            del target[key]
            with pytest.raises(ConfigError, match="missing"):
                load_test_config(tmp_path, data)
            if isinstance(value, dict):
                check_section(value, (*path, key))
        data = yaml_data()
        target = data
        for part in path:
            target = target[part]
        target["poling_interval"] = 300
        with pytest.raises(ConfigError, match="extra_forbidden"):
            load_test_config(tmp_path, data)

    check_section(original, ())


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("rss.polling_interval", 0),
        ("rss.polling_interval", "300"),
        ("rss.polling_interval", True),
        ("ad_detection.spam_threshold", 1.1),
        ("ad_detection.blocking.source", "other"),
        ("ad_detection.blocking.threshold", -0.1),
        ("ad_detection.blocking.threshold", float("nan")),
        ("delivery.rich_message_mode", "canary"),
        ("delivery.diagnostics.enabled", "false"),
        ("recommendations.max_user_vectors", 1001),
        ("media.overlay_font_size", 7),
        ("duplicates.threshold", 1.1),
        ("vector_store.embeddings.revision", "main"),
        ("vector_store.embeddings.revision", ""),
    ],
)
def test_invalid_types_ranges_and_enums(tmp_path: Path, path: str, value: object) -> None:
    data = yaml_data()
    *parts, key = path.split(".")
    target = data
    for part in parts:
        target = target[part]
    target[key] = value
    with pytest.raises(ConfigError, match=path):
        load_test_config(tmp_path, data)


def test_above_one_block_threshold_still_disables_blocking(tmp_path: Path) -> None:
    data = yaml_data()
    data["ad_detection"]["blocking"]["threshold"] = 1.8
    assert load_test_config(tmp_path, data).ad_detection.blocking.threshold == 1.8


@pytest.mark.parametrize("token", [None, "", "   "])
def test_missing_required_secret(tmp_path: Path, token: str | None) -> None:
    environment = {} if token is None else {"BOT_TOKEN": token}
    with pytest.raises(ConfigError, match="BOT_TOKEN"):
        load_config(env_file=tmp_path / "absent.env", environ=environment)


def test_dotenv_whitelist_and_environment_precedence(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "BOT_TOKEN=123:dotenv\nDATABASE_URL=sqlite+aiosqlite:///:memory:\n"
        "ADMIN_ID=999\nRSS_POLLING_INTERVAL=1\nRICH_MESSAGE_MODE=on\n"
        'SHOW_MESSAGE_METADATA={"enabled":false}\n',
        encoding="utf-8",
    )
    loaded = load_config(env_file=dotenv, environ={})
    assert loaded.telegram.bot_token.get_secret_value() == "123:dotenv"
    assert loaded.database.url == "sqlite+aiosqlite:///:memory:"
    loaded = load_config(
        env_file=dotenv,
        environ={
            "BOT_TOKEN": "123:environment",
            "DATABASE_URL": "postgresql+asyncpg://user:credential@localhost/news",
            "RSS_POLLING_INTERVAL": "1",
            "DELIVERY__DIAGNOSTICS__ENABLED": "false",
        },
    )
    assert loaded.telegram.bot_token.get_secret_value() == "123:environment"
    assert loaded.database.url.endswith("@localhost/news")
    assert "credential" not in repr(loaded)
    assert "123:environment" not in repr(loaded)
    assert loaded.rss.polling_interval == yaml_data()["rss"]["polling_interval"]
    assert loaded.telegram.admin_id == yaml_data()["telegram"]["admin_id"]
    assert loaded.delivery.rich_message_mode == yaml_data()["delivery"]["rich_message_mode"]
    assert loaded.delivery.diagnostics.enabled


@pytest.mark.parametrize(
    "key", ["token", "bot_token", "api_key", "secret", "password", "private_key"]
)
def test_nested_secret_fields_rejected(tmp_path: Path, key: str) -> None:
    data = yaml_data()
    data["delivery"][key] = "sensitive-test-value"
    with pytest.raises(ConfigError) as exc:
        load_test_config(tmp_path, data)
    assert "sensitive-test-value" not in str(exc.value)
    with pytest.raises(ConfigError):
        reject_yaml_secrets({"nested": [{key: "sensitive-test-value"}]})


def test_url_credentials_rejected_in_yaml(tmp_path: Path) -> None:
    data = yaml_data()
    data["database"]["url"] = "postgresql://user:sensitive-test-value@localhost/db"
    with pytest.raises(ConfigError) as exc:
        load_test_config(tmp_path, data)
    assert "sensitive-test-value" not in str(exc.value)


def test_missing_malformed_and_non_mapping_yaml(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    with pytest.raises(ConfigError, match="missing"):
        load_config(path)
    for value in ("telegram: [sensitive-test-value", "[1, 2]", "null"):
        path.write_text(value)
        with pytest.raises(ConfigError) as exc:
            load_config(path)
        assert "sensitive-test-value" not in str(exc.value)


def test_validation_errors_do_not_expose_credentials(tmp_path: Path) -> None:
    data = yaml_data()
    data["rss"]["polling_interval"] = "sensitive-test-value"
    with pytest.raises(ConfigError) as exc:
        load_test_config(tmp_path, data)
    assert "sensitive-test-value" not in str(exc.value)
    data = config.model_dump()
    data["telegram"]["bot_token"] = {"password": "sensitive-test-value"}
    with pytest.raises(ValidationError) as validation:
        Config.model_validate(data)
    assert "sensitive-test-value" not in str(validation.value)


def test_loader_uses_repository_path_outside_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    loaded = load_config(env_file=tmp_path / "absent.env", environ={"BOT_TOKEN": "123:test"})
    assert loaded.app.base_dir == ROOT


@pytest.mark.parametrize("offline", [False, True])
def test_alembic_loads_config_without_touching_production(tmp_path: Path, offline: bool) -> None:
    # Percent-encoded credentials must survive ConfigParser interpolation.
    result = subprocess.run(
        ["uv", "run", "alembic", "upgrade", "11ede5b96d96", "--sql"]
        if offline
        else ["uv", "run", "alembic", "upgrade", "11ede5b96d96"],
        cwd=ROOT,
        env={
            **os.environ,
            "BOT_TOKEN": "123:test",
            "DATABASE_URL": f"sqlite+aiosqlite:///{tmp_path}/isolated.db?test=encoded%25",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    if offline:
        assert "CREATE TABLE" in result.stdout
        assert not (tmp_path / "isolated.db").exists()
    else:
        assert (tmp_path / "isolated.db").exists()


def test_yaml_defaults_preserved(tmp_path: Path) -> None:
    yaml_config = load_config(
        ROOT / "config.yaml", env_file=tmp_path / "absent.env", environ={"BOT_TOKEN": "123:test"}
    )
    assert yaml_config.telegram.admin_id == yaml_data()["telegram"]["admin_id"]
    assert yaml_config.rss.hubs.urls == yaml_data()["rss"]["hubs"]["urls"]
    assert yaml_config.delivery.rich_message_mode == yaml_data()["delivery"]["rich_message_mode"]
    assert yaml_config.models.local_files_only
    # Portable embedding identity: pinned BGE-M3 snapshot, never an absolute path.
    embeddings = yaml_data()["vector_store"]["embeddings"]
    assert embeddings["model"] == "BAAI/bge-m3"
    assert embeddings["revision"] == "5617a9f61b028005a4858fdac845db406aefb181"
    assert yaml_config.vector_store.embeddings.model == embeddings["model"]
    assert yaml_config.vector_store.embeddings.revision == embeddings["revision"]
    assert not yaml_config.commands.analyze.scoring_reasons


def test_delivery_yaml_visibility_contract(tmp_path: Path) -> None:
    yaml_config = load_config(
        ROOT / "config.yaml", env_file=tmp_path / "absent.env", environ={"BOT_TOKEN": "123:test"}
    )
    assert yaml_config.delivery.diagnostics.enabled
    assert yaml_config.delivery.diagnostics.show.model_dump() == {
        "ad_score": False,
        "meme_score": False,
        "content_type": False,
        "ml_ad_probability": True,
        "match": True,
        "duplicate": True,
        "scoring_reasons": False,
    }
    assert yaml_config.delivery.ui.original_link
    assert yaml_config.delivery.ui.media_status


def test_main_injects_typed_secret_into_bot(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    import main

    bot = Mock()
    monkeypatch.setattr(main, "Bot", bot)
    monkeypatch.setattr(main, "AiohttpSession", Mock())
    monkeypatch.setattr(main, "Dispatcher", Mock())
    monkeypatch.setattr(config.telegram, "bot_token", SecretStr("123:isolated-main"))
    main.Application().setup_bot()
    assert bot.call_args.kwargs["token"] == "123:isolated-main"


async def test_session_engine_uses_typed_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    from database.session import create_engine

    monkeypatch.setattr(config.database, "url", "sqlite+aiosqlite:///:memory:")
    engine = create_engine()
    try:
        assert str(engine.url) == config.database.url
    finally:
        await engine.dispose()


@pytest.mark.parametrize("url", [None, 123, ""])
def test_database_override_does_not_hide_invalid_yaml(tmp_path: Path, url: object) -> None:
    data = yaml_data()
    data["database"]["url"] = url
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError, match="database.url"):
        load_config(
            path,
            env_file=tmp_path / "absent.env",
            environ={"BOT_TOKEN": "123:test", "DATABASE_URL": "sqlite+aiosqlite:///:memory:"},
        )


@pytest.mark.parametrize(
    "document",
    [
        "rss: {}\nrss: {}\n",
        "rss:\n  <<: {polling_interval: 300}\n  <<: {max_polling_interval: 3600}\n",
        "rss:\n  polling_interval: 300\n  polling_interval: 900\n",
        "secret-sensitive-name: 1\nsecret-sensitive-name: 2\n",
        "rss:\n  <<: &base {polling_interval: 300}\n  polling_interval: 900\n",
    ],
)
def test_duplicate_yaml_keys_rejected(tmp_path: Path, document: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(document)
    with pytest.raises(ConfigError, match="Duplicate YAML mapping key at line") as exc:
        load_config(path, env_file=tmp_path / "absent", environ={"BOT_TOKEN": "123:test"})
    assert "secret-sensitive-name" not in str(exc.value)


@pytest.mark.parametrize(
    ("section", "lower", "upper"),
    [
        ("rss", "polling_interval", "max_polling_interval"),
        ("ad_detection.training", "uncertain_low", "uncertain_high"),
        ("ad_detection.admin_buttons", "uncertainty_min", "uncertainty_max"),
        ("ad_detection.scorer.length", "min", "max"),
    ],
)
def test_ordered_bounds(tmp_path: Path, section: str, lower: str, upper: str) -> None:
    data = yaml_data()
    target = data
    for part in section.split("."):
        target = target[part]
    target[lower], target[upper] = target[upper], target[lower]
    with pytest.raises(ConfigError, match=section):
        load_test_config(tmp_path, data)
    target[upper] = target[lower]
    load_test_config(tmp_path, data)


def test_database_serialization_redacts_all_url_forms(tmp_path: Path) -> None:
    for url in (
        "postgresql+asyncpg://user:sensitive-password@localhost/news",
        "postgresql+asyncpg://localhost/news?password=sensitive-password",
    ):
        loaded = load_config(
            env_file=tmp_path / "absent",
            environ={"BOT_TOKEN": "123:test", "DATABASE_URL": url},
        )
        assert loaded.database.url == url
        assert loaded.model_dump()["database"]["url"] == "**********"
        assert "sensitive-password" not in loaded.model_dump_json()
        assert "sensitive-password" not in repr(loaded)
        assert loaded.database.model_dump()["url"] == "**********"


@pytest.mark.parametrize("offline", [False, True])
def test_model_loading_uses_yaml_offline_policy(
    monkeypatch: pytest.MonkeyPatch, offline: bool
) -> None:
    from unittest.mock import MagicMock

    from ml.ad_detector import AdDetector

    tokenizer = MagicMock()
    model = MagicMock()
    monkeypatch.setattr("ml.ad_detector.AutoTokenizer.from_pretrained", tokenizer)
    monkeypatch.setattr("ml.ad_detector.AutoModelForSequenceClassification.from_pretrained", model)
    monkeypatch.setattr(config.models, "local_files_only", offline)
    detector = AdDetector()
    detector._load_model()
    assert tokenizer.call_args.kwargs["local_files_only"] is offline
    assert model.call_args.kwargs["local_files_only"] is offline


@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("model_name", [None, "other/model"])
def test_vectorizer_uses_yaml_offline_policy(
    monkeypatch: pytest.MonkeyPatch, offline: bool, model_name: str | None
) -> None:
    import sys
    from types import ModuleType
    from unittest.mock import MagicMock

    from ml.vectorizer import TextVectorizer

    model = MagicMock()
    module = ModuleType("sentence_transformers")
    monkeypatch.setattr(module, "SentenceTransformer", model, raising=False)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setattr(config.models, "local_files_only", offline)
    vectorizer = TextVectorizer(model_name)
    assert vectorizer.model is model.return_value
    model.assert_called_once_with(
        model_name or config.vector_store.embeddings.model,
        revision=config.vector_store.embeddings.revision if model_name is None else None,
        local_files_only=offline,
    )


@pytest.mark.parametrize("offline", [False, True])
def test_training_uses_yaml_offline_policy(monkeypatch: pytest.MonkeyPatch, offline: bool) -> None:
    from importlib import import_module
    from unittest.mock import Mock

    training = import_module("scripts.train_ad_model")

    tokenizer = Mock()
    # Stop at the model-loading boundary; no weights, optimization or files needed.
    model = Mock(side_effect=RuntimeError("stop before training"))
    monkeypatch.setattr(training.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(training.AutoModelForSequenceClassification, "from_pretrained", model)
    monkeypatch.setattr(training.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(config.models, "local_files_only", offline)
    with pytest.raises(RuntimeError, match="stop before training"):
        training.train_model(["sample"] * 10, [0, 1] * 5)
    assert tokenizer.call_args.kwargs["local_files_only"] is offline
    assert model.call_args.kwargs["local_files_only"] is offline


def test_ad_scorer_default_and_partial_weight_overrides() -> None:
    import math

    from ml.scoring import AdScorer

    default_scorer = AdScorer()
    assert default_scorer.weights == {
        **config.ad_detection.scorer.weights.model_dump(exclude={"length_penalty"}),
    }
    # Typed scorer weights guarantee every consumed key exists.
    assert set(default_scorer.weights) == {
        "keywords",
        "links",
        "emoji_ratio",
        "caps_ratio",
        "w1",
        "w2",
    }
    # Partial overrides keep historical per-key algorithm fallbacks at read sites.
    partial = AdScorer({"keywords": 0.5})
    assert partial.weights == {"keywords": 0.5}
    text = "https://example.com @example_user"
    unit = 0.4 + (1 - math.exp(-0.5)) * 0.15  # historical w1/w2 fallbacks
    expected = unit * (
        config.ad_detection.scorer.pattern_weights.url
        + config.ad_detection.scorer.pattern_weights.mention
    )
    assert partial.score(text).total_score == pytest.approx(expected, abs=0.01)
    # Explicit full-key overrides still take precedence over YAML values.
    heavy = AdScorer({"keywords": 1.0})
    assert (
        heavy.score("Казино и букмекер предлагают скидку!").total_score
        > default_scorer.score("Казино и букмекер предлагают скидку!").total_score
    )


def test_training_params_default_and_injected_seam(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from importlib import import_module
    from unittest.mock import Mock

    import torch

    from core.config import AdDetectionTrainingConfig

    training = import_module("scripts.train_ad_model")

    injected = AdDetectionTrainingConfig(
        models_dir="./models-test",
        model_version="test_v1",
        batch_size=2,
        epochs=1,
        learning_rate=5e-5,
        min_samples=1,
        min_text_len=1,
        uncertain_low=0.2,
        uncertain_high=0.8,
        target_recall=0.9,
        max_precision_drop=0.05,
    )

    def run_and_capture(
        overrides: AdDetectionTrainingConfig | None, classifier_lr: float
    ) -> tuple[float, float]:
        tokenizer = Mock()
        model_factory = Mock()
        encoder_param = torch.nn.Parameter(torch.zeros(1))
        classifier_param = torch.nn.Parameter(torch.zeros(1))
        model_factory.return_value.to.return_value = model_factory.return_value
        model_factory.return_value.named_parameters.return_value = [
            ("encoder.layer.11.attention", encoder_param),
            ("classifier.weight", classifier_param),
        ]
        model_factory.return_value.parameters.return_value = [encoder_param, classifier_param]
        adamw = Mock(side_effect=RuntimeError("stop after optimizer"))
        monkeypatch.setattr(training.AutoTokenizer, "from_pretrained", tokenizer)
        monkeypatch.setattr(
            training.AutoModelForSequenceClassification, "from_pretrained", model_factory
        )
        monkeypatch.setattr(training.torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(training.torch.optim, "AdamW", adamw)
        with pytest.raises(RuntimeError, match="stop after optimizer"):
            training.train_model(["sample"] * 10, [0, 1] * 5, overrides, classifier_lr)
        groups = adamw.call_args.args[0]
        assert len(groups) == 2
        expected_encoder_lr = (
            overrides.learning_rate if overrides else config.ad_detection.training.learning_rate
        )
        assert groups[0]["lr"] == pytest.approx(expected_encoder_lr)
        assert groups[1]["lr"] == pytest.approx(classifier_lr)
        return groups[0]["lr"], groups[1]["lr"]

    # Injected overrides drive both optimizer parameter-group rates.
    run_and_capture(injected, 2e-3)
    # Default path keeps YAML encoder rate and the historical classifier rate.
    run_and_capture(None, 1e-3)

    decision = training.make_decision(
        {"recall_ad": 0.5, "precision_ad": 0.5, "uncertain_rate": 0.1},
        None,
        injected,
    )
    assert decision[0] == "manual_review"  # recall 0.5 < injected target_recall 0.9
    relaxed = injected.model_copy(update={"target_recall": 0.3})
    decision_relaxed = training.make_decision(
        {"recall_ad": 0.5, "precision_ad": 0.5, "uncertain_rate": 0.1},
        None,
        relaxed,
    )
    assert decision_relaxed[0] == "accept"  # recall 0.5 >= relaxed target_recall 0.3
