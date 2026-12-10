"""Khám phá mô hình trên Hugging Face Hub và kiểm tra thư mục cache cục bộ."""

from __future__ import annotations

from typing import Any

import pandas as pd
from huggingface_hub import HfApi, scan_cache_dir, snapshot_download

from src.config import FALLBACK_TRANSLATION_MODELS, MODEL_REGISTRY


def search_hub_models(
    pipeline_tag: str = "zero-shot-classification",
    *,
    search_query: str | None = "mDeBERTa-v3-base-xnli",
    limit: int = 5,
    api: HfApi | None = None,
) -> pd.DataFrame:
    """Tìm kiếm các mô hình công khai miễn phí trên Hugging Face Hub (không cần Access Token)."""
    client = api or HfApi()
    models = list(
        client.list_models(
            pipeline_tag=pipeline_tag,
            search=search_query,
            sort="downloads",
            limit=limit,
        )
    )

    rows: list[dict[str, Any]] = []
    for m in models:
        rows.append(
            {
                "model_id": m.id,
                "pipeline_tag": getattr(m, "pipeline_tag", pipeline_tag) or pipeline_tag,
                "downloads": getattr(m, "downloads", 0) or 0,
                "likes": getattr(m, "likes", 0) or 0,
                "library": getattr(m, "library_name", "transformers") or "transformers",
                "gated": bool(getattr(m, "gated", False)),
            }
        )
    return pd.DataFrame(rows)


def get_model_catalog_table() -> pd.DataFrame:
    """Trả về bảng mô tả mô hình duy nhất đang được cấu hình cho MyTravelHelper."""
    rows = []
    for spec in MODEL_REGISTRY.values():
        rows.append(
            {
                "Vai trò": spec.key,
                "Tên mô hình (Repo ID)": spec.repo_id,
                "Tác vụ (Task)": spec.pipeline_task,
                "Ngôn ngữ hỗ trợ": spec.languages,
                "Số tham số": spec.parameters,
                "Dung lượng (MB)": spec.approx_size_mb,
                "Lý do lựa chọn": spec.rationale,
            }
        )
    return pd.DataFrame(rows)


def get_translation_models_table() -> pd.DataFrame:
    """Trả về bảng thông tin các mô hình dịch cục bộ dự phòng (Helsinki-NLP Opus-MT)."""
    try:
        cache_info = scan_cache_dir()
        cached_map = {repo.repo_id: round(repo.size_on_disk / (1024 * 1024), 1) for repo in cache_info.repos}
    except Exception:
        cached_map = {}

    rows = []
    for spec in FALLBACK_TRANSLATION_MODELS.values():
        rows.append(
            {
                "Vai trò": spec.key,
                "Tên mô hình (Repo ID)": spec.repo_id,
                "Chiều dịch": spec.languages,
                "Dung lượng ước tính (MB)": spec.approx_size_mb,
                "Đã tải trong cache": spec.repo_id in cached_map,
                "Lý do lựa chọn": spec.rationale,
            }
        )
    return pd.DataFrame(rows)


def inspect_local_cache() -> pd.DataFrame:
    """Kiểm tra trạng thái cache cục bộ (~/.cache/huggingface/hub) mà không lưu file nặng vào dự án."""
    rows: list[dict[str, Any]] = []
    try:
        cache_info = scan_cache_dir()
        cached_map = {repo.repo_id: repo for repo in cache_info.repos}
    except Exception:
        cached_map = {}

    for spec in MODEL_REGISTRY.values():
        repo_entry = cached_map.get(spec.repo_id)
        if repo_entry is not None:
            size_mb = round(repo_entry.size_on_disk / (1024 * 1024), 1)
            rows.append(
                {
                    "model_key": spec.key,
                    "repo_id": spec.repo_id,
                    "cached_locally": True,
                    "size_on_disk_mb": size_mb,
                    "revisions": len(repo_entry.revisions),
                    "cache_location": str(repo_entry.repo_path),
                }
            )
        else:
            rows.append(
                {
                    "model_key": spec.key,
                    "repo_id": spec.repo_id,
                    "cached_locally": False,
                    "size_on_disk_mb": 0.0,
                    "revisions": 0,
                    "cache_location": "(sẽ tự động tải ở lần chạy đầu tiên)",
                }
            )
    return pd.DataFrame(rows)


def ensure_models_downloaded() -> dict[str, str]:
    """Đảm bảo mô hình mDeBERTa-v3 đã có trong ~/.cache/huggingface/hub (nằm ngoài thư mục bài nộp)."""
    try:
        cache_info = scan_cache_dir()
        cached_map = {repo.repo_id: str(repo.repo_path) for repo in cache_info.repos}
    except Exception:
        cached_map = {}

    resolved_paths: dict[str, str] = {}
    for spec in MODEL_REGISTRY.values():
        if spec.repo_id in cached_map:
            resolved_paths[spec.repo_id] = cached_map[spec.repo_id]
        else:
            local_dir = snapshot_download(
                repo_id=spec.repo_id,
                allow_patterns=["*.json", "*.txt", "*.safetensors", "spm.model"],
            )
            resolved_paths[spec.repo_id] = str(local_dir)
    return resolved_paths
