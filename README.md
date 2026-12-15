[![Python 3.12+](assets/readme/python.svg)](pyproject.toml)
[![Telegram Bot](assets/readme/telegram.svg)](bot/)

# Smart News Aggregator Bot

The bot collects posts from Telegram channels, X/Twitter, and RSS/Atom feeds,
filters ads, and automatically delivers posts to a single Telegram chat.

## Features

- 📡 **Multiple sources.** The bot reads RSS/Atom feeds directly and uses
  RSSHub for Telegram channels and X/Twitter.
- 🛡️ **Ad filtering.** The local ruRoBERTa language model estimates whether a
  post is an ad. The bot skips delivery when the score reaches the configured
  threshold.
- 🧠 **Model training.** An administrator labels posts as ads or regular
  content. The [training script](scripts/train_ad_model.py) fine-tunes the
  classifier on those examples.
- 🎯 **Personalized ranking.** Ratings update the reader's preference profile
  in the SQL database. The bot compares that profile with BGE-M3 post
  embeddings stored in ChromaDB. Posts similar to ones the reader liked rank
  higher in the personalized selection, and posts similar to ones they
  disliked rank lower.
- 💬 **Rich formatting in Telegram.** The bot preserves quotes, links, lists,
  emphasis, and spoilers. It can deliver long text and media in a single
  Telegram Rich Message. [Examples in the delivery tests](tests/test_rich_delivery.py)

## Subscriptions and delivery

Send `/start` to the bot, then add a source with `/subscribe @channel`. You can
also pass a channel link, an X profile link, or an RSS feed URL to the same
command. Use `/sources` to see your subscriptions.

On posts with enough text, the bot shows **👍 Интересно** (Interested) and
**👎 Неинтересно** (Not interested) buttons.

## Run locally

You need Python 3.12+, Git, `uv`, and a Telegram bot token. To subscribe to
Telegram channels or X/Twitter, configure an accessible RSSHub instance with the
corresponding routes.

```bash
git clone https://github.com/Zundar/smart_news_aggregator_bot.git
cd smart_news_aggregator_bot
uv sync --locked --no-dev
cp .env.example .env
```

Set `BOT_TOKEN` in `.env`. The bot uses SQLite by default. For ML-based ad
filtering, put the trained classifier at the path set by
`ad_detection.ml.model_name` in [config.yaml](config.yaml). If
`models.local_files_only` is `true`, prepare the BGE-M3 cache with the revision
specified in the configuration.

From the repository root, apply the database migrations and start the bot.

```bash
uv run --no-sync alembic upgrade head
uv run --no-sync python main.py
```

Open your bot in Telegram and send `/start`.

## Configuration

[config.yaml](config.yaml) contains the runtime settings. All keys are required.
The [config loader](core/config.py) validates types and ranges and rejects unknown
or duplicate keys.

- Set `BOT_TOKEN` and the optional `DATABASE_URL` in `.env` or the process
  environment. Environment variables take precedence.
- Set `SMART_NEWS_CONFIG_PATH` in `.env` or in the environment to load an
  installation-specific YAML file. The public configuration sets `telegram.admin_id`
  to `0`. Set your administrator ID in the installation's YAML.
- `rss.hubs.urls` specifies RSSHub endpoints. `rss.polling_interval` controls
  how often the bot checks sources.
- `ad_detection.blocking` selects the scoring source (model or rules) and the
  ad threshold. Set `duplicates.enabled` to `true` to show duplicates or
  `false` to filter them.
- `delivery.ui.original_link` and `delivery.ui.media_status` independently
  control the original post link and media status. Diagnostic options are
  under `delivery.diagnostics`.
- `vector_store.embeddings` specifies the embedding model and its revision.
  `HF_HOME` sets the model cache location.

## Development and operations

For development, `uv sync --locked` also installs dependencies from the `dev`
group.

```bash
uv run ruff check .
BOT_TOKEN=123456:test-placeholder HF_HUB_OFFLINE=1 uv run pytest
```

`uv run pre-commit install` installs the Git hooks defined in
[.pre-commit-config.yaml](.pre-commit-config.yaml). See the
[validation guide](runbooks/validation.md) for checks that run before a commit or
push.

Linux deployments can use the
[user-level systemd unit](deploy/systemd/smart-news-aggregator-bot.service).
Keep the installation-specific configuration and runtime data outside version
control. After deploying a reviewed revision, check fresh logs with
`journalctl --user -u smart-news-aggregator-bot.service`. Use
[`scripts/train_ad_model_bg.sh`](scripts/train_ad_model_bg.sh) to train the
classifier in the background.

MIT license.

## Additional command

`/feed` opens a selection of recent posts from your subscriptions, ranked by your ratings.
