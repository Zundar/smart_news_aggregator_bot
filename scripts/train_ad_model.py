"""
Скрипт для обучения ML-модели распознавания рекламы.

Использует данные из user_actions (размеченные администратором посты)
для дообучения модели ruRoberta.

Запуск:
    uv run python scripts/train_ad_model.py
"""

import asyncio
import json
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from core.config import AdDetectionTrainingConfig, config
from core.logger import logger, setup_logging

# Инициализация логгера для скрипта
setup_logging(log_level="INFO")

# ======================
# ЗАГРУЗКА ДАННЫХ
# ======================


async def load_training_data() -> tuple[list[str], list[int]]:
    """Загрузка размеченных данных из БД."""
    from sqlalchemy import select

    from database.models import Message, UserAction
    from database.session import get_session

    params = config.ad_detection.training
    min_text_len = params.min_text_len

    texts: list[str] = []
    labels: list[int] = []

    async with get_session() as session:
        # JOIN user_actions с messages для получения текста
        stmt = select(Message.content, UserAction.label).join(
            Message, UserAction.post_id == Message.id
        )
        result = await session.execute(stmt)
        rows = result.all()

    for text, label in rows:
        if text and len(text) >= min_text_len:
            texts.append(text)
            labels.append(1 if label == "ad" else 0)

    return texts, labels


# ======================
# ОБУЧЕНИЕ
# ======================


def select_threshold_by_target_recall(
    probs: NDArray[np.float32],
    y_true: NDArray[np.int64],
    target_recall: float,
) -> tuple[float, float, float, bool]:
    """
    Pick threshold on validation set to satisfy target recall.

    If multiple thresholds satisfy target recall, choose the one with best precision.
    If no threshold satisfies target recall, choose max recall (with precision tie-break).
    """
    thresholds = sorted({float(t) for t in probs.tolist()} | {0.0, 0.5, 1.0}, reverse=True)

    best_threshold = 0.5
    best_precision = 0.0
    best_recall = 0.0
    found_target = False
    eps = 1e-9

    for threshold in thresholds:
        y_pred = (probs >= threshold).astype(int)
        precision = float(precision_score(y_true, y_pred, zero_division=0))
        recall = float(recall_score(y_true, y_pred, zero_division=0))

        if recall >= target_recall:
            if (
                (not found_target)
                or (precision > best_precision + eps)
                or (abs(precision - best_precision) <= eps and threshold > best_threshold)
            ):
                best_threshold = threshold
                best_precision = precision
                best_recall = recall
                found_target = True
            continue

        if not found_target:
            if (
                (recall > best_recall + eps)
                or (abs(recall - best_recall) <= eps and precision > best_precision + eps)
                or (
                    abs(recall - best_recall) <= eps
                    and abs(precision - best_precision) <= eps
                    and threshold > best_threshold
                )
            ):
                best_threshold = threshold
                best_precision = precision
                best_recall = recall

    return best_threshold, best_precision, best_recall, found_target


def train_model(
    texts: list[str],
    labels: list[int],
    overrides: AdDetectionTrainingConfig | None = None,
    classifier_lr: float = 1e-3,
) -> tuple[AutoModelForSequenceClassification, AutoTokenizer, dict[str, float | int]]:
    """Обучение модели на данных."""
    # Typed YAML params; optional explicit overrides keep the injection seam.
    training_params = overrides or config.ad_detection.training
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Используем устройство: {device}")

    # Разделение на train/val
    x_train, x_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    logger.info(f"Train: {len(x_train)}, Val: {len(x_val)}")

    # Подсчёт весов классов для борьбы с дисбалансом
    # ad=51, not_ad=557 → вес ad будет ~10x выше
    n_not_ad = sum(1 for label in y_train if label == 0)
    n_ad = sum(1 for label in y_train if label == 1)
    weight_not_ad = len(y_train) / (2 * n_not_ad) if n_not_ad > 0 else 1.0
    weight_ad = len(y_train) / (2 * n_ad) if n_ad > 0 else 1.0
    class_weights = torch.tensor([weight_not_ad, weight_ad]).to(device)
    logger.info(f"Веса классов: not_ad={weight_not_ad:.2f}, ad={weight_ad:.2f}")

    # Загрузка модели
    model_name = config.ad_detection.ml.model_name
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, local_files_only=config.models.local_files_only
    )  # type: ignore[no-untyped-call]
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, local_files_only=config.models.local_files_only
    ).to(device)

    # Заморозка encoder слоёв, кроме последних 2 (layer 10, 11) + classifier
    # Полная заморозка не работает — embeddings не подходят для ad-detection
    logger.info("Заморозка encoder слоёв 0-9 (обучаем 10-11 + classifier)...")
    for name, param in model.named_parameters():
        if "encoder.layer." in name:
            layer_num = int(name.split("encoder.layer.")[1].split(".")[0])
            if layer_num < 10:  # Замораживаем слои 0-9
                param.requires_grad = False
        elif "embeddings" in name:
            param.requires_grad = False
        # classifier остаётся requires_grad=True

    # Подсчёт обучаемых параметров
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"Обучаемых параметров: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    logger.info("Создание оптимизатора...")
    # Differential learning rate:
    # - encoder слои: learning_rate из typed config (стандартный fine-tuning LR)
    # - classifier head: 1e-3 по умолчанию (высокий LR для новых слоёв), переопределяется явно
    encoder_lr = training_params.learning_rate

    # Группируем параметры по learning rate
    encoder_params = []
    classifier_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if "classifier" in name:
                classifier_params.append(param)
            else:
                encoder_params.append(param)

    logger.info(f"Learning rate: encoder={encoder_lr}, classifier={classifier_lr}")
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": encoder_lr},
            {"params": classifier_params, "lr": classifier_lr},
        ]
    )

    # Обучение
    epochs = training_params.epochs
    model.train()
    logger.info(f"Начало обучения: {epochs} эпох, {len(x_train)} примеров")

    import sys

    try:
        for epoch in range(epochs):
            total_loss = 0.0
            for i, (text, label) in enumerate(zip(x_train, y_train)):
                if i == 0:
                    logger.info(f"Epoch {epoch + 1}: начало обработки примеров...")
                    sys.stdout.flush()
                    sys.stderr.flush()
                    # Диагностика первой итерации
                    logger.info(f"  Первый пример: {len(text)} символов, label={label}")
                    sys.stderr.flush()

                optimizer.zero_grad()

                try:
                    inputs = tokenizer(
                        text, return_tensors="pt", truncation=True, max_length=128
                    ).to(device)
                    if i == 0:
                        logger.info("  Токенизация успешна")
                        sys.stderr.flush()
                except Exception as e:
                    logger.exception(f"Ошибка токенизации: {e}")
                    raise

                try:
                    if i == 0:
                        logger.info("  Forward pass...")
                        sys.stderr.flush()
                    # Используем CrossEntropyLoss с весами классов
                    outputs = model(**inputs)  # Без labels - получаем только logits
                    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
                    loss = loss_fn(outputs.logits, torch.tensor([label]).to(device))
                    if i == 0:
                        logger.info("  Forward pass успешен")
                        sys.stderr.flush()
                    loss.backward()
                    if i == 0:
                        logger.info("  Backward pass успешен")
                        sys.stderr.flush()
                    optimizer.step()
                    if i == 0:
                        logger.info(f"  Первая итерация завершена! Loss: {loss.item():.4f}")
                        sys.stderr.flush()
                except Exception as e:
                    logger.exception(f"Ошибка при обработке примера {i}: {e}")
                    raise

                total_loss += loss.item()

                # Прогресс каждые 100 примеров
                if (i + 1) % 100 == 0:
                    logger.info(f"  Epoch {epoch + 1}: {i + 1}/{len(x_train)} примеров обработано")

            avg_loss = total_loss / len(x_train)
            logger.info(f"Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f}")
    except Exception as e:
        logger.exception(f"Ошибка при обучении: {e}")
        raise

    # Валидация
    model.eval()
    probs_list: list[float] = []

    logger.info("Начало валидации...")
    with torch.no_grad():
        for text in x_val:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(
                device
            )
            logits = model(**inputs).logits
            p_ad = torch.softmax(logits, dim=1)[0, 1].item()
            probs_list.append(p_ad)

    probs = np.asarray(probs_list, dtype=np.float32)
    y_val_np = np.asarray(y_val, dtype=np.int64)
    target_recall = training_params.target_recall

    best_threshold, precision, recall, target_reached = select_threshold_by_target_recall(
        probs=probs,
        y_true=y_val_np,
        target_recall=target_recall,
    )
    y_pred = (probs >= best_threshold).astype(int)

    # Диагностика предсказаний
    logger.info("Статистика вероятностей p_ad:")
    logger.info(f"  min: {probs.min():.4f}, max: {probs.max():.4f}, mean: {probs.mean():.4f}")
    logger.info(
        f"  Auto-selected threshold: {best_threshold:.4f} "
        f"(target_recall={target_recall:.2f}, reached={target_reached})"
    )
    logger.info(
        f"  Predicted ad (p>={best_threshold:.4f}): {sum(y_pred)}, "
        f"not_ad (p<{best_threshold:.4f}): {len(y_pred) - sum(y_pred)}"
    )
    logger.info(f"  Реальных ad в валидации: {sum(y_val)}, not_ad: {len(y_val) - sum(y_val)}")

    # Проверить предсказания для реальных ad примеров
    ad_probs = [p for p, y in zip(probs, y_val) if y == 1]
    if ad_probs:
        logger.info(
            f"  Для реальных ad примеров: min={min(ad_probs):.4f}, max={max(ad_probs):.4f}, mean={np.mean(ad_probs):.4f}"
        )

    uncertain_low = training_params.uncertain_low
    uncertain_high = training_params.uncertain_high
    uncertain_rate = np.mean((probs >= uncertain_low) & (probs <= uncertain_high))

    metrics: dict[str, float | int] = {
        "precision_ad": round(float(precision), 4),
        "recall_ad": round(float(recall), 4),
        "decision_threshold": round(float(best_threshold), 4),
        "target_recall_reached": int(target_reached),
        "uncertain_rate": round(float(uncertain_rate), 4),
        "train_size": len(x_train),
        "val_size": len(x_val),
    }

    return model, tokenizer, metrics


# ======================
# РЕШЕНИЕ: ACCEPT / ROLLBACK / MANUAL_REVIEW
# ======================


def make_decision(
    metrics: Mapping[str, float],
    prev_metrics: Mapping[str, float] | None,
    params: AdDetectionTrainingConfig | None = None,
) -> tuple[str, list[str]]:
    """Логика принятия решения по модели."""
    # Typed YAML params; optional explicit overrides keep the injection seam.
    params = params or config.ad_detection.training
    target_recall = params.target_recall
    max_precision_drop = params.max_precision_drop

    reasons = []
    decision = "undecided"

    recall = metrics["recall_ad"]
    precision = metrics["precision_ad"]
    uncertain_rate = metrics["uncertain_rate"]

    if recall >= target_recall:
        reasons.append(f"recall >= target ({recall:.2f} >= {target_recall})")

    if prev_metrics:
        if recall < prev_metrics.get("recall_ad", 0):
            reasons.append("recall decreased")

        prev_precision = prev_metrics.get("precision_ad", 0)
        if precision < prev_precision - max_precision_drop:
            reasons.append(
                f"precision dropped ({precision:.2f} < {prev_precision:.2f} - {max_precision_drop})"
            )

        if uncertain_rate > prev_metrics.get("uncertain_rate", 1.0):
            reasons.append("uncertainty increased")

    if "recall decreased" in reasons or "precision dropped" in " ".join(reasons):
        decision = "rollback"
    elif recall >= target_recall:
        prev_uncertain = prev_metrics.get("uncertain_rate", 1.0) if prev_metrics else 1.0
        if uncertain_rate <= prev_uncertain:
            decision = "accept"
        else:
            decision = "manual_review"
    else:
        decision = "manual_review"

    return decision, reasons


# ======================
# MAIN
# ======================


def main() -> None:
    """Основная функция обучения."""
    params = config.ad_detection.training

    models_dir = Path(params.models_dir)
    model_version = params.model_version
    min_samples = params.min_samples

    logger.info("=" * 50)
    logger.info(f"Начало обучения модели: {model_version}")
    logger.info(f"Параметры: {params}")
    logger.info("=" * 50)

    # Загрузка данных
    texts, labels = asyncio.run(load_training_data())

    logger.info(f"Загружено примеров: {len(texts)}")
    logger.info(f"  - ad: {sum(labels)}")
    logger.info(f"  - not_ad: {len(labels) - sum(labels)}")

    if len(texts) < min_samples:
        logger.error(f"Недостаточно данных: {len(texts)} < {min_samples}")
        print(f"\n❌ Недостаточно данных для обучения: {len(texts)} < {min_samples}")
        return

    # Обучение
    model, tokenizer, metrics = train_model(texts, labels, params)

    # Загрузка предыдущих метрик (если есть)
    prev_metrics = None
    prev_report_path = models_dir / f"training_report_{model_version}.json"
    if prev_report_path.exists():
        with open(prev_report_path, encoding="utf-8") as f:
            prev_metrics = json.load(f)
        logger.info(f"Загружены предыдущие метрики: {prev_metrics}")

    # Решение
    decision, reasons = make_decision(metrics, prev_metrics, params)

    # Сохранение модели
    model_path = models_dir / model_version
    os.makedirs(model_path, exist_ok=True)

    model.save_pretrained(model_path)  # type: ignore[attr-defined]
    tokenizer.save_pretrained(model_path)  # type: ignore[attr-defined]

    logger.info(f"Модель сохранена: {model_path}")

    # Сохранение отчёта
    report = {
        "model_version": model_version,
        "timestamp": datetime.now(UTC).isoformat(),
        **metrics,
        "decision_hint": decision,
        "reasons": reasons,
    }

    report_path = models_dir / f"training_report_{model_version}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Вывод результатов
    print("\n" + "=" * 50)
    print("=== РЕЗУЛЬТАТЫ ВАЛИДАЦИИ ===")
    print(f"Precision (ad): {metrics['precision_ad']:.3f}")
    print(f"Recall (ad):    {metrics['recall_ad']:.3f}")
    print(f"Threshold:      {metrics['decision_threshold']:.3f}")
    print(f"Uncertain rate: {metrics['uncertain_rate']:.2%}")
    print()
    print("=== РЕКОМЕНДАЦИЯ ===")
    print(f"Решение: {decision}")
    for r in reasons:
        print(f"  - {r}")
    print()
    print(f"Модель сохранена: {model_path}")
    print(f"Отчёт сохранён: {report_path}")
    print("=" * 50)

    # Корректное завершение логгера (иначе enqueue=True блокирует выход)
    logger.info("Завершение скрипта...")
    logger.complete()  # Дождаться записи всех логов


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"FATAL: {e}")
        import traceback

        traceback.print_exc()
    finally:
        # Принудительное завершение на случай зависания loguru
        logger.info("Выход...")
        logger.remove()  # Удалить все handlers
        import os

        os._exit(0)  # Жёсткий выход, игнорируя все потоки
