"""Quản lý duy nhất 1 pipeline cục bộ (MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) trên CPU."""

from __future__ import annotations

import time
from typing import Any, Callable

import torch
from transformers import pipeline

from src.config import MODEL_REGISTRY


class ModelManager:
    """Quản lý duy nhất 1 mô hình Zero-Shot NLI đa ngôn ngữ trên CPU cho toàn bộ ứng dụng.

    Mô hình: ``MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`` (~531.8 MB)
    """

    def __init__(
        self,
        *,
        zero_shot_pipe: Callable[..., Any] | None = None,
        device: int = -1,
    ) -> None:
        self._zero_shot: Callable[..., Any] | None = zero_shot_pipe
        self._load_time_ms: float | None = 0.0 if zero_shot_pipe is not None else None
        self.device = device  # -1 ép chạy trên CPU

    @property
    def zero_shot(self) -> Callable[..., Any]:
        """Tải lười (lazy-load) pipeline mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 trên CPU."""
        if self._zero_shot is None:
            spec = MODEL_REGISTRY["zero_shot"]
            t0 = time.perf_counter()
            self._zero_shot = pipeline(
                spec.pipeline_task,
                model=spec.repo_id,
                device=self.device,
                batch_size=16,
            )
            self._load_time_ms = round((time.perf_counter() - t0) * 1000, 1)
        return self._zero_shot

    def preload_all(self) -> dict[str, float]:
        """Tải sẵn mô hình duy nhất vào bộ nhớ RAM và trả về thời gian tải (ms)."""
        _ = self.zero_shot
        return {"zero_shot": self._load_time_ms or 0.0}

    def runtime_status(self) -> dict[str, Any]:
        """Trả về thông tin môi trường PyTorch và trạng thái mô hình."""
        spec = MODEL_REGISTRY["zero_shot"]
        return {
            "torch_version": torch.__version__,
            "device": "CPU" if self.device == -1 else f"CUDA:{self.device}",
            "cuda_available": bool(torch.cuda.is_available()),
            "model_id": spec.repo_id,
            "loaded": self._zero_shot is not None,
            "load_time_ms": self._load_time_ms,
        }
