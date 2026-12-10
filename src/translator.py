"""Module dịch máy tách biệt cho MyTravelHelper (googletrans 4.x + fallback Opus-MT + tùy chọn Cloud API).

Kiến trúc tách lớp (decoupled translation layer) cho phép thay đổi dịch vụ dịch
(`googletrans`, Google Cloud Translation API v2/v3, hoặc mô hình cục bộ Helsinki-NLP Opus-MT)
mà không ảnh hưởng đến phần phân tích NLP (`review_analyzer.py`, `request_analyzer.py`)
hay giao diện Streamlit (`app.py`).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import html
import importlib.metadata
import os
import re
import time
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any, Coroutine, Protocol, TypeVar

import httpx
from dotenv import load_dotenv

# Tải biến môi trường từ tệp .env cục bộ nếu có (không ghi đè biến hệ thống)
load_dotenv(override=False)

T = TypeVar("T")

MAX_GOOGLETRANS_CHARS = 15_000
DEFAULT_CHUNK_CHARS = 3_800

OPUS_MT_MODELS: dict[tuple[str, str], str] = {
    ("vi", "en"): "Helsinki-NLP/opus-mt-vi-en",
    ("en", "vi"): "Helsinki-NLP/opus-mt-en-vi",
}

SUPPORTED_LANGUAGE_NAMES: dict[str, str] = {
    "auto": "Tự động phát hiện (Auto)",
    "vi": "Tiếng Việt (vi)",
    "en": "Tiếng Anh (en)",
    "fr": "Tiếng Pháp (fr)",
    "ja": "Tiếng Nhật (ja)",
    "ko": "Tiếng Hàn (ko)",
    "zh-cn": "Tiếng Trung Giản thể (zh-cn)",
    "zh-tw": "Tiếng Trung Phồn thể (zh-tw)",
    "th": "Tiếng Thái (th)",
    "es": "Tiếng Tây Ban Nha (es)",
    "de": "Tiếng Đức (de)",
}

# Các ký tự có dấu đặc trưng của tiếng Việt để dự phòng nhận diện ngoại tuyến
_VIETNAMESE_DIACRITICS_RE = re.compile(
    r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]",
    flags=re.IGNORECASE,
)
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_ALPHA_RE = re.compile(r"[A-Za-zÀ-ỹ\u3040-\u9fff\uac00-\ud7af]")


class TranslationError(RuntimeError):
    """Ngoại lệ khi dịch máy hoặc phát hiện ngôn ngữ thất bại."""


@dataclass(frozen=True)
class LanguageDetectionResult:
    """Kết quả phát hiện ngôn ngữ đầu vào."""

    lang: str
    confidence: float | None
    provider: str
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TranslationResult:
    """Kết quả dịch máy kèm siêu dữ liệu kiểm chứng và fallback."""

    original_text: str
    translated_text: str
    src_lang: str
    dest_lang: str
    detected_lang: str
    confidence: float | None
    provider: str
    used_fallback: bool
    fallback_reason: str | None
    actually_translated: bool
    latency_ms: float
    chunks: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TranslationBackend(Protocol):
    """Giao diện chuẩn cho mọi backend dịch máy có thể thay thế nóng."""

    name: str

    async def detect_async(self, text: str) -> LanguageDetectionResult:
        """Phát hiện ngôn ngữ của văn bản (bất đồng bộ)."""
        ...

    async def translate_chunk_async(
        self,
        text: str,
        src: str,
        dest: str,
    ) -> tuple[str, str, float | None]:
        """Dịch một đoạn văn bản và trả về ``(translated_text, detected_src, confidence)``."""
        ...


def normalize_lang_code(lang: str | None) -> str:
    """Chuẩn hóa mã ngôn ngữ (vd: 'VI' -> 'vi', 'en-US' -> 'en', 'zh-CN' -> 'zh-cn')."""
    if not lang:
        return "auto"
    code = lang.strip().lower().replace("_", "-")
    if code in ("zh", "zh-cn", "zh-hans"):
        return "zh-cn"
    if code in ("zh-tw", "zh-hant"):
        return "zh-tw"
    if "-" in code and code.split("-")[0] in ("en", "vi", "fr", "es", "de", "ja", "ko", "th"):
        return code.split("-")[0]
    return code


def format_language_name(code: str) -> str:
    """Trả về tên ngôn ngữ dễ đọc cho giao diện."""
    norm = normalize_lang_code(code)
    return SUPPORTED_LANGUAGE_NAMES.get(norm, f"Ngôn ngữ ({norm})")


def swap_direction(src: str, dest: str) -> tuple[str, str]:
    """Đảo chiều dịch Anh <-> Việt (nếu src='auto' thì đảo theo dest hiện tại)."""
    s = normalize_lang_code(src)
    d = normalize_lang_code(dest)
    if s == "auto":
        return (d, "en" if d == "vi" else "vi")
    return (d, s)


def get_googletrans_package_version() -> str:
    """Trả về phiên bản gói googletrans đã cài đặt (ví dụ '4.0.2')."""
    try:
        return importlib.metadata.version("googletrans")
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _normalize_for_comparison(text: str) -> str:
    """Chuẩn hóa chuỗi để kiểm tra xem kết quả có thực sự đã được dịch hay chưa."""
    nfkc = unicodedata.normalize("NFKC", text).strip().lower()
    return re.sub(r"\s+", " ", nfkc)


def check_translation_changed(
    original: str,
    translated: str,
    src_lang: str,
    dest_lang: str,
) -> bool:
    """Kiểm tra xem văn bản trả về có thực sự được dịch so với bản gốc không.

    Lưu ý: ``googletrans`` mặc định khi lỗi có thể trả lại nguyên văn bản gốc.
    Hàm này giúp phát hiện trường hợp trả về không đổi khi dịch giữa 2 ngôn ngữ khác nhau.
    """
    src_norm = normalize_lang_code(src_lang)
    dest_norm = normalize_lang_code(dest_lang)
    orig_norm = _normalize_for_comparison(original)
    trans_norm = _normalize_for_comparison(translated)

    if not trans_norm:
        return False
    if src_norm != "auto" and src_norm == dest_norm:
        return False
    # Nếu chuỗi chỉ toàn số/ký tự đặc biệt (không có chữ cái) thì không kỳ vọng thay đổi
    if not _ALPHA_RE.search(original):
        return False
    return orig_norm != trans_norm


def split_text_for_translation(text: str, max_chars: int = DEFAULT_CHUNK_CHARS) -> list[str]:
    """Chia văn bản dài thành các đoạn <= ``max_chars`` theo ranh giới đoạn văn / câu."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    paragraphs = re.split(r"\n{2,}", cleaned)
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    def _flush() -> None:
        nonlocal current_parts, current_len
        if current_parts:
            chunks.append("\n\n".join(current_parts))
            current_parts = []
            current_len = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            added_len = len(para) + (2 if current_parts else 0)
            if current_len + added_len > max_chars:
                _flush()
            current_parts.append(para)
            current_len += len(para) + (2 if len(current_parts) > 1 else 0)
            continue

        # Đoạn đơn quá dài -> tách theo câu
        _flush()
        sentences = re.split(r"(?<=[.!?。！？])\s+", para)
        sent_buf: list[str] = []
        sent_len = 0
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > max_chars:
                if sent_buf:
                    chunks.append(" ".join(sent_buf))
                    sent_buf = []
                    sent_len = 0
                # Cắt cứng theo ranh giới từ nếu câu quá dài không có dấu câu
                start = 0
                while start < len(sent):
                    end = min(len(sent), start + max_chars)
                    if end < len(sent):
                        space_pos = sent.rfind(" ", start, end)
                        if space_pos > start + max_chars // 2:
                            end = space_pos
                    chunks.append(sent[start:end].strip())
                    start = end
                continue

            if sent_len + len(sent) + (1 if sent_buf else 0) > max_chars:
                chunks.append(" ".join(sent_buf))
                sent_buf = [sent]
                sent_len = len(sent)
            else:
                sent_buf.append(sent)
                sent_len += len(sent) + (1 if len(sent_buf) > 1 else 0)
        if sent_buf:
            chunks.append(" ".join(sent_buf))

    _flush()
    return chunks


def _run_async(coro: Coroutine[Any, Any, T]) -> T:
    """Chạy coroutine an toàn trong cả script Python/Streamlit lẫn Jupyter Notebook.

    - Trong `.py` / Streamlit: gọi trực tiếp ``asyncio.run(coro)``.
    - Trong Jupyter (đã có event loop đang chạy): chạy ``asyncio.run`` trên luồng phụ
      để tránh lỗi ``RuntimeError: asyncio.run() cannot be called from a running event loop``.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result()


def _heuristic_detect_language(text: str) -> tuple[str, float]:
    """Nhận diện ngôn ngữ ngoại tuyến cơ bản (phục vụ fallback khi mất mạng/bị chặn)."""
    if _VIETNAMESE_DIACRITICS_RE.search(text):
        return "vi", 0.92
    if _CJK_RE.search(text):
        if re.search(r"[\u3040-\u30ff]", text):
            return "ja", 0.88
        if re.search(r"[\uac00-\ud7af]", text):
            return "ko", 0.88
        return "zh-cn", 0.80
    # Từ khóa tiếng Việt không dấu phổ biến (nhẹ)
    vi_common = re.findall(
        r"\b(?:khach san|du lich|nha hang|may bay|phong|nhan vien|khong|rat|cua|cho minh)\b",
        text.lower(),
    )
    if len(vi_common) >= 2:
        return "vi", 0.72
    return "en", 0.80


class GoogleTransBackend:
    """Backend dịch miễn phí sử dụng ``googletrans`` 4.x (bất đồng bộ, ``raise_exception=True``)."""

    name = "googletrans"

    def __init__(self, *, timeout: float = 15.0, raise_exception: bool = True) -> None:
        self.timeout = timeout
        self.raise_exception = raise_exception

    async def detect_async(self, text: str) -> LanguageDetectionResult:
        t0 = time.perf_counter()
        try:
            from googletrans import Translator

            async with Translator(raise_exception=self.raise_exception) as translator:
                detected = await asyncio.wait_for(
                    translator.detect(text[:1500]),
                    timeout=self.timeout,
                )
            lang = normalize_lang_code(getattr(detected, "lang", None) or "auto")
            conf_raw = getattr(detected, "confidence", None)
            confidence = float(conf_raw) if isinstance(conf_raw, (int, float)) else None
            return LanguageDetectionResult(
                lang=lang,
                confidence=confidence,
                provider=self.name,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )
        except Exception as exc:
            raise TranslationError(f"googletrans detect thất bại: {exc}") from exc

    async def translate_chunk_async(
        self,
        text: str,
        src: str,
        dest: str,
    ) -> tuple[str, str, float | None]:
        try:
            from googletrans import Translator

            async with Translator(raise_exception=self.raise_exception) as translator:
                result = await asyncio.wait_for(
                    translator.translate(text, src=src, dest=dest),
                    timeout=self.timeout,
                )
            translated = str(getattr(result, "text", "") or "").strip()
            detected_src = normalize_lang_code(getattr(result, "src", None) or src)
            conf_raw = getattr(result, "confidence", None)
            confidence = float(conf_raw) if isinstance(conf_raw, (int, float)) else None
            if not translated:
                raise TranslationError("googletrans trả về chuỗi rỗng.")
            return translated, detected_src, confidence
        except TranslationError:
            raise
        except Exception as exc:
            raise TranslationError(f"googletrans translate thất bại: {exc}") from exc


class LocalOpusMTFallbackBackend:
    """Backend dịch cục bộ dự phòng dùng ``Helsinki-NLP/opus-mt-vi-en`` và ``opus-mt-en-vi``."""

    name = "local_opus_mt"

    def __init__(self, *, device: str = "cpu") -> None:
        self.device = device
        self._loaded: dict[tuple[str, str], tuple[Any, Any]] = {}

    def supports_pair(self, src: str, dest: str) -> bool:
        return (normalize_lang_code(src), normalize_lang_code(dest)) in OPUS_MT_MODELS

    def _load_pair(self, src: str, dest: str) -> tuple[Any, Any]:
        pair = (normalize_lang_code(src), normalize_lang_code(dest))
        if pair not in OPUS_MT_MODELS:
            raise TranslationError(
                f"Fallback cục bộ Opus-MT hiện chỉ hỗ trợ cặp vi<->en (không hỗ trợ {pair[0]}->{pair[1]})."
            )
        if pair not in self._loaded:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            repo_id = OPUS_MT_MODELS[pair]
            tokenizer = AutoTokenizer.from_pretrained(repo_id)
            model = AutoModelForSeq2SeqLM.from_pretrained(repo_id)
            model.to(torch.device(self.device))
            model.eval()
            self._loaded[pair] = (tokenizer, model)
        return self._loaded[pair]

    def _translate_sync(self, text: str, src: str, dest: str) -> str:
        import torch

        tokenizer, model = self._load_pair(src, dest)
        # Tách câu để tránh vượt ngưỡng 512 token của MarianMT
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            return text.strip()

        outputs: list[str] = []
        batch_size = 8
        with torch.no_grad():
            for i in range(0, len(sentences), batch_size):
                batch = sentences[i : i + batch_size]
                encoded = tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                )
                encoded = {k: v.to(model.device) for k, v in encoded.items()}
                generated = model.generate(**encoded, max_new_tokens=512)
                decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
                outputs.extend(d.strip() for d in decoded)
        return " ".join(outputs).strip()

    async def detect_async(self, text: str) -> LanguageDetectionResult:
        t0 = time.perf_counter()
        lang, conf = _heuristic_detect_language(text)
        return LanguageDetectionResult(
            lang=lang,
            confidence=conf,
            provider=self.name,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    async def translate_chunk_async(
        self,
        text: str,
        src: str,
        dest: str,
    ) -> tuple[str, str, float | None]:
        resolved_src = normalize_lang_code(src)
        resolved_dest = normalize_lang_code(dest)
        conf: float | None = None
        if resolved_src == "auto":
            resolved_src, conf = _heuristic_detect_language(text)
        if resolved_src == resolved_dest:
            return text.strip(), resolved_src, conf

        translated = await asyncio.to_thread(self._translate_sync, text, resolved_src, resolved_dest)
        return translated, resolved_src, conf


class GoogleCloudTranslationBackend:
    """Backend tùy chọn cho Google Cloud Translation API (đọc thông tin từ biến môi trường / `.env`).

    Hỗ trợ:
    - Basic (v2) qua biến môi trường ``GOOGLE_TRANSLATE_API_KEY`` (REST API chính thức).
    - Advanced (v3) qua ``GOOGLE_APPLICATION_CREDENTIALS`` + ``GOOGLE_CLOUD_PROJECT``
      (yêu cầu cài thêm gói ``google-cloud-translate``).
    """

    name = "google_cloud"

    def __init__(self, *, timeout: float = 15.0) -> None:
        load_dotenv(override=False)
        self.timeout = timeout
        self.api_key = os.getenv("GOOGLE_TRANSLATE_API_KEY", "").strip()
        self.project_id = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
        self.location = os.getenv("GOOGLE_CLOUD_LOCATION", "global").strip() or "global"
        self.credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()

    def is_configured(self) -> bool:
        return bool(self.api_key or (self.project_id and self.credentials_path))

    async def detect_async(self, text: str) -> LanguageDetectionResult:
        t0 = time.perf_counter()
        if self.api_key:
            url = "https://translation.googleapis.com/language/translate/v2/detect"
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, params={"key": self.api_key}, json={"q": text[:1500]})
                if resp.status_code != 200:
                    raise TranslationError(f"Cloud Translation v2 detect HTTP {resp.status_code}: {resp.text[:200]}")
                data = resp.json()
            det = data["data"]["detections"][0][0]
            return LanguageDetectionResult(
                lang=normalize_lang_code(det["language"]),
                confidence=float(det.get("confidence", 0.0)),
                provider="google_cloud_v2",
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )

        if self.project_id:
            try:
                from google.cloud import translate_v3 as translate
            except ImportError as exc:
                raise TranslationError(
                    "Chưa cài thư viện 'google-cloud-translate' cho Cloud Translation API v3."
                ) from exc

            def _detect_v3() -> tuple[str, float | None]:
                client = translate.TranslationServiceClient()
                parent = f"projects/{self.project_id}/locations/{self.location}"
                response = client.detect_language(content=text[:1500], parent=parent, mime_type="text/plain")
                top = response.languages[0]
                return normalize_lang_code(top.language_code), float(top.confidence)

            lang, conf = await asyncio.to_thread(_detect_v3)
            return LanguageDetectionResult(
                lang=lang,
                confidence=conf,
                provider="google_cloud_v3",
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )

        raise TranslationError(
            "Google Cloud Translation API chưa được cấu hình. "
            "Hãy thiết lập GOOGLE_TRANSLATE_API_KEY (v2) hoặc GOOGLE_APPLICATION_CREDENTIALS + GOOGLE_CLOUD_PROJECT (v3) trong .env."
        )

    async def translate_chunk_async(
        self,
        text: str,
        src: str,
        dest: str,
    ) -> tuple[str, str, float | None]:
        if self.api_key:
            url = "https://translation.googleapis.com/language/translate/v2"
            payload: dict[str, Any] = {"q": text, "target": dest, "format": "text"}
            if src != "auto":
                payload["source"] = src
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, params={"key": self.api_key}, json=payload)
                if resp.status_code != 200:
                    raise TranslationError(f"Cloud Translation v2 HTTP {resp.status_code}: {resp.text[:200]}")
                data = resp.json()
            item = data["data"]["translations"][0]
            translated = html.unescape(item["translatedText"])
            detected_src = normalize_lang_code(item.get("detectedSourceLanguage", src))
            return translated, detected_src, None

        if self.project_id:
            try:
                from google.cloud import translate_v3 as translate
            except ImportError as exc:
                raise TranslationError(
                    "Chưa cài thư viện 'google-cloud-translate' cho Cloud Translation API v3."
                ) from exc

            def _translate_v3() -> tuple[str, str]:
                client = translate.TranslationServiceClient()
                parent = f"projects/{self.project_id}/locations/{self.location}"
                kwargs: dict[str, Any] = {
                    "parent": parent,
                    "contents": [text],
                    "mime_type": "text/plain",
                    "target_language_code": dest,
                }
                if src != "auto":
                    kwargs["source_language_code"] = src
                response = client.translate_text(**kwargs)
                tr = response.translations[0]
                det = normalize_lang_code(tr.detected_language_code or src)
                return tr.translated_text, det

            translated, detected_src = await asyncio.to_thread(_translate_v3)
            return translated, detected_src, None

        raise TranslationError(
            "Google Cloud Translation API chưa được cấu hình trong biến môi trường hoặc tệp .env."
        )


def get_cloud_translation_config_status() -> dict[str, Any]:
    """Kiểm tra trạng thái cấu hình Cloud Translation API (không bao giờ lộ khóa bí mật)."""
    load_dotenv(override=False)
    has_api_key = bool(os.getenv("GOOGLE_TRANSLATE_API_KEY", "").strip())
    has_project = bool(os.getenv("GOOGLE_CLOUD_PROJECT", "").strip())
    creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    creds_exists = bool(creds_path and os.path.isfile(creds_path))
    return {
        "v2_api_key_set": has_api_key,
        "v3_project_set": has_project,
        "v3_credentials_file_exists": creds_exists,
        "ready": has_api_key or (has_project and creds_exists),
    }


class TranslationService:
    """Bộ điều phối dịch máy: gọi backend chính, kiểm chứng kết quả và tự động fallback khi lỗi."""

    def __init__(
        self,
        primary: TranslationBackend | None = None,
        fallback: TranslationBackend | None = None,
        *,
        enable_fallback: bool = True,
        max_chunk_chars: int = DEFAULT_CHUNK_CHARS,
    ) -> None:
        self.primary: TranslationBackend = primary or GoogleTransBackend(raise_exception=True)
        self.fallback: TranslationBackend | None = (
            fallback if fallback is not None else (LocalOpusMTFallbackBackend() if enable_fallback else None)
        )
        self.enable_fallback = enable_fallback and self.fallback is not None
        self.max_chunk_chars = max_chunk_chars

    async def detect_language_async(self, text: str) -> LanguageDetectionResult:
        """Phát hiện ngôn ngữ đầu vào (tự động dự phòng nếu backend chính lỗi)."""
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("Văn bản cần nhận diện ngôn ngữ không được để trống.")
        try:
            return await self.primary.detect_async(cleaned)
        except Exception:
            if self.enable_fallback and self.fallback is not None:
                return await self.fallback.detect_async(cleaned)
            lang, conf = _heuristic_detect_language(cleaned)
            return LanguageDetectionResult(lang=lang, confidence=conf, provider="heuristic_offline", latency_ms=0.1)

    def detect_language(self, text: str) -> LanguageDetectionResult:
        """Phiên bản đồng bộ của ``detect_language_async`` (dùng trong `.py` / Streamlit)."""
        return _run_async(self.detect_language_async(text))

    async def _run_backend_on_chunks(
        self,
        backend: TranslationBackend,
        chunks: list[str],
        src: str,
        dest: str,
    ) -> tuple[str, str, float | None]:
        translated_chunks: list[str] = []
        detected_src = src
        confidence: float | None = None
        for idx, chunk in enumerate(chunks):
            tr_chunk, det, conf = await backend.translate_chunk_async(chunk, src=src, dest=dest)
            translated_chunks.append(tr_chunk)
            if idx == 0:
                detected_src = det
                confidence = conf
        return "\n\n".join(translated_chunks), detected_src, confidence

    async def translate_async(
        self,
        text: str,
        src: str = "auto",
        dest: str = "en",
    ) -> TranslationResult:
        """Dịch văn bản bất đồng bộ kèm kiểm chứng thay đổi và fallback tự động."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Văn bản cần dịch không được để trống.")

        cleaned = text.strip()
        src_norm = normalize_lang_code(src)
        dest_norm = normalize_lang_code(dest)
        t0 = time.perf_counter()

        # Trường hợp cùng ngôn ngữ rõ ràng -> không cần gọi API
        if src_norm != "auto" and src_norm == dest_norm:
            return TranslationResult(
                original_text=cleaned,
                translated_text=cleaned,
                src_lang=src_norm,
                dest_lang=dest_norm,
                detected_lang=src_norm,
                confidence=1.0,
                provider="passthrough",
                used_fallback=False,
                fallback_reason=None,
                actually_translated=False,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                chunks=1,
            )

        chunks = split_text_for_translation(cleaned, max_chars=self.max_chunk_chars)
        primary_error: str | None = None

        try:
            translated, detected_src, confidence = await self._run_backend_on_chunks(
                self.primary, chunks, src_norm, dest_norm
            )
            effective_src = detected_src if detected_src != "auto" else src_norm

            # Nếu src='auto' và ngôn ngữ phát hiện trùng ngôn ngữ đích -> passthrough hợp lệ
            if effective_src == dest_norm:
                return TranslationResult(
                    original_text=cleaned,
                    translated_text=translated,
                    src_lang=src_norm,
                    dest_lang=dest_norm,
                    detected_lang=effective_src,
                    confidence=confidence,
                    provider=self.primary.name,
                    used_fallback=False,
                    fallback_reason=None,
                    actually_translated=False,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                    chunks=len(chunks),
                )

            changed = check_translation_changed(cleaned, translated, effective_src, dest_norm)
            if not changed and _ALPHA_RE.search(cleaned):
                raise TranslationError(
                    f"Backend '{self.primary.name}' trả về văn bản giống hệt đầu vào khi dịch {effective_src} -> {dest_norm}."
                )

            return TranslationResult(
                original_text=cleaned,
                translated_text=translated,
                src_lang=src_norm,
                dest_lang=dest_norm,
                detected_lang=effective_src,
                confidence=confidence,
                provider=self.primary.name,
                used_fallback=False,
                fallback_reason=None,
                actually_translated=changed,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                chunks=len(chunks),
            )
        except Exception as exc:
            primary_error = str(exc)

        # Kích hoạt fallback cục bộ (Helsinki-NLP/opus-mt-vi-en hoặc opus-mt-en-vi)
        if self.enable_fallback and self.fallback is not None:
            fb_src = src_norm
            if fb_src == "auto":
                fb_det = await self.fallback.detect_async(cleaned)
                fb_src = fb_det.lang
            try:
                translated, detected_src, confidence = await self._run_backend_on_chunks(
                    self.fallback, chunks, fb_src, dest_norm
                )
                changed = check_translation_changed(cleaned, translated, detected_src, dest_norm)
                return TranslationResult(
                    original_text=cleaned,
                    translated_text=translated,
                    src_lang=src_norm,
                    dest_lang=dest_norm,
                    detected_lang=detected_src,
                    confidence=confidence,
                    provider=self.fallback.name,
                    used_fallback=True,
                    fallback_reason=primary_error,
                    actually_translated=changed,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                    chunks=len(chunks),
                )
            except Exception as fb_exc:
                raise TranslationError(
                    f"Cả dịch vụ chính ({self.primary.name}: {primary_error}) "
                    f"và fallback ({self.fallback.name}: {fb_exc}) đều thất bại."
                ) from fb_exc

        raise TranslationError(f"Dịch máy thất bại ({self.primary.name}): {primary_error}")

    def translate(
        self,
        text: str,
        src: str = "auto",
        dest: str = "en",
    ) -> TranslationResult:
        """Phiên bản đồng bộ của ``translate_async``."""
        return _run_async(self.translate_async(text, src=src, dest=dest))


_SERVICE_CACHE: dict[tuple[str, bool], TranslationService] = {}


def get_translation_service(
    provider: str = "googletrans",
    *,
    enable_fallback: bool = True,
) -> TranslationService:
    """Factory tạo (và tái sử dụng) ``TranslationService`` theo tên nhà cung cấp."""
    key = (provider.strip().lower(), bool(enable_fallback))
    if key in _SERVICE_CACHE:
        return _SERVICE_CACHE[key]

    shared_fallback = LocalOpusMTFallbackBackend() if enable_fallback else None
    if key[0] == "googletrans":
        primary: TranslationBackend = GoogleTransBackend(raise_exception=True)
    elif key[0] in ("local_opus_mt", "opus_mt", "local"):
        primary = shared_fallback or LocalOpusMTFallbackBackend()
        shared_fallback = None
    elif key[0] in ("google_cloud", "cloud", "cloud_translate"):
        primary = GoogleCloudTranslationBackend()
    else:
        raise ValueError(
            f"Không hỗ trợ translation provider '{provider}'. "
            "Các lựa chọn hợp lệ: 'googletrans', 'local_opus_mt', 'google_cloud'."
        )

    service = TranslationService(
        primary=primary,
        fallback=shared_fallback,
        enable_fallback=bool(shared_fallback is not None),
    )
    _SERVICE_CACHE[key] = service
    return service


async def translate_text_async(
    text: str,
    src: str = "auto",
    dest: str = "en",
    *,
    provider: str = "googletrans",
    enable_fallback: bool = True,
    service: TranslationService | None = None,
) -> str:
    """Hàm bất đồng bộ chuẩn để dịch văn bản (dùng trực tiếp với ``await`` trong Notebook)."""
    svc = service or get_translation_service(provider, enable_fallback=enable_fallback)
    res = await svc.translate_async(text, src=src, dest=dest)
    return res.translated_text


def translate_text(
    text: str,
    src: str = "auto",
    dest: str = "en",
    *,
    provider: str = "googletrans",
    enable_fallback: bool = True,
    service: TranslationService | None = None,
) -> str:
    """Hàm công khai chuẩn ``translate_text(text, src, dest)`` tách rời dịch vụ dịch máy."""
    svc = service or get_translation_service(provider, enable_fallback=enable_fallback)
    return svc.translate(text, src=src, dest=dest).translated_text


async def translate_with_metadata_async(
    text: str,
    src: str = "auto",
    dest: str = "en",
    *,
    provider: str = "googletrans",
    enable_fallback: bool = True,
    service: TranslationService | None = None,
) -> TranslationResult:
    """Dịch bất đồng bộ và trả về đầy đủ ``TranslationResult`` (provider, detected_lang, fallback)."""
    svc = service or get_translation_service(provider, enable_fallback=enable_fallback)
    return await svc.translate_async(text, src=src, dest=dest)


def translate_with_metadata(
    text: str,
    src: str = "auto",
    dest: str = "en",
    *,
    provider: str = "googletrans",
    enable_fallback: bool = True,
    service: TranslationService | None = None,
) -> TranslationResult:
    """Dịch đồng bộ và trả về đầy đủ ``TranslationResult``."""
    svc = service or get_translation_service(provider, enable_fallback=enable_fallback)
    return svc.translate(text, src=src, dest=dest)


async def detect_language_async(
    text: str,
    *,
    provider: str = "googletrans",
    enable_fallback: bool = True,
    service: TranslationService | None = None,
) -> LanguageDetectionResult:
    """Phát hiện ngôn ngữ bất đồng bộ."""
    svc = service or get_translation_service(provider, enable_fallback=enable_fallback)
    return await svc.detect_language_async(text)


def detect_language(
    text: str,
    *,
    provider: str = "googletrans",
    enable_fallback: bool = True,
    service: TranslationService | None = None,
) -> LanguageDetectionResult:
    """Phát hiện ngôn ngữ đồng bộ."""
    svc = service or get_translation_service(provider, enable_fallback=enable_fallback)
    return svc.detect_language(text)
