"""
ML Ad Detector logic using ruRoberta-base.

Implements asynchronous inference to support high-load bot operation
without blocking the main event loop.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from core.config import config
from core.logger import logger


class AdDetector:
    """
    ML-based Ad Detector using ruRoberta-base.

    Features:
    - Lazy loading of model/tokenizer
    - Thread-based async inference (non-blocking)
    - Returns probability of 'ad' class
    """

    def __init__(self) -> None:
        self.model_name = config.ad_detection.ml.model_name
        self.tokenizer: Any | None = None
        self.model: Any | None = None
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._loaded = False
        self._lock = asyncio.Lock()

    def _load_model(self) -> None:
        """Synchronous model loading (run in executor)."""
        import time

        logger.info(f"Loading ML model: {self.model_name}...")
        start_time = time.perf_counter()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, local_files_only=config.models.local_files_only
            )  # type: ignore[no-untyped-call]
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, local_files_only=config.models.local_files_only
            )
            # Ensure model is in eval mode
            self.model.eval()
            self._loaded = True

            load_time = time.perf_counter() - start_time
            # HF models usually have get_memory_footprint method
            size_mb = self.model.get_memory_footprint() / (1024 * 1024)

            logger.info(
                f"ML model loaded successfully: {self.model_name}",
                model=self.model_name,
                version=self.model.config.transformers_version,  # Log transformers version used
                load_time_seconds=round(load_time, 3),
                size_mb=round(size_mb, 2),
            )
        except Exception as e:
            logger.error(f"Failed to load ML model: {e}")
            raise

    async def _ensure_loaded(self) -> None:
        """Ensure model is loaded, loading it asynchronously if needed."""
        if self._loaded:
            return

        async with self._lock:
            if not self._loaded:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(self._executor, self._load_model)

    def _predict_sync(self, text: str) -> float:
        """
        Run inference synchronously.

        Args:
            text: Input text

        Returns:
            Probability of class 1 (Ad)
        """
        if not self.model or not self.tokenizer:
            raise RuntimeError("Model not loaded")

        # Basic preprocessing
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512, padding=True
        )

        with torch.no_grad():
            outputs = self.model(**inputs)
            # Apply softmax to get probabilities
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            # Get probability of class 1 (Ad)
            # Assuming binary classification where 0=NotAd, 1=Ad
            # If the model is not fine-tuned yet, this might be garbage, but code structure works.
            p_ad = probs[0][1].item()

        return p_ad

    async def predict(self, text: str) -> float:
        """
        Predict probability of text being an ad.

        Args:
            text: Input post text

        Returns:
            float: Probability (0.0 - 1.0)
        """
        await self._ensure_loaded()

        loop = asyncio.get_running_loop()
        try:
            p_ad = await loop.run_in_executor(self._executor, self._predict_sync, text)
            return p_ad
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return 0.5  # Return uncertainty on failure


# Global instance
ad_detector = AdDetector()
