"""Kiểm thử đơn vị và tích hợp cho module dịch máy tách biệt src/translator.py."""

from __future__ import annotations

import pytest

from src.translator import (
    GoogleCloudTranslationBackend,
    LanguageDetectionResult,
    TranslationError,
    TranslationService,
    check_translation_changed,
    detect_language,
    get_cloud_translation_config_status,
    split_text_for_translation,
    swap_direction,
    translate_text,
    translate_with_metadata,
)


class _FailingPrimaryBackend:
    """Backend giả lập lỗi HTTP 429 để kiểm thử cơ chế fallback."""

    name = "mock_blocked_googletrans"

    async def detect_async(self, text: str) -> LanguageDetectionResult:
        raise TranslationError("HTTP 429 Too Many Requests")

    async def translate_chunk_async(self, text: str, src: str, dest: str) -> tuple[str, str, float | None]:
        raise TranslationError("HTTP 429 Too Many Requests")


class _NoOpPrimaryBackend:
    """Backend giả lập lỗi im lặng (trả nguyên bản gốc không dịch)."""

    name = "mock_noop_googletrans"

    async def detect_async(self, text: str) -> LanguageDetectionResult:
        return LanguageDetectionResult(lang="vi", confidence=1.0, provider=self.name, latency_ms=1.0)

    async def translate_chunk_async(self, text: str, src: str, dest: str) -> tuple[str, str, float | None]:
        return text, "vi", 1.0


class _StubFallbackBackend:
    """Backend fallback nhẹ để kiểm thử độc lập không cần tải nặng mô hình."""

    name = "stub_local_opus_mt"

    async def detect_async(self, text: str) -> LanguageDetectionResult:
        return LanguageDetectionResult(lang="vi", confidence=0.95, provider=self.name, latency_ms=0.5)

    async def translate_chunk_async(self, text: str, src: str, dest: str) -> tuple[str, str, float | None]:
        if dest == "en":
            return "Translated to English by fallback.", "vi", 0.95
        return "Đã dịch sang Tiếng Việt bằng fallback.", "en", 0.95


def test_check_translation_changed_and_swap_direction() -> None:
    assert check_translation_changed("Xin chào Đà Nẵng", "Hello Da Nang", "vi", "en") is True
    assert check_translation_changed("Xin chào Đà Nẵng", "Xin chào Đà Nẵng", "vi", "en") is False
    assert check_translation_changed("Hello", "Hello", "en", "en") is False
    assert check_translation_changed("12345", "12345", "vi", "en") is False

    assert swap_direction("vi", "en") == ("en", "vi")
    assert swap_direction("en", "vi") == ("vi", "en")
    assert swap_direction("auto", "en") == ("en", "vi")
    assert swap_direction("auto", "vi") == ("vi", "en")


def test_split_text_for_translation_preserves_chunks_under_limit() -> None:
    para = "Phòng khách sạn rất sạch sẽ và rộng rãi. " * 20
    long_text = f"{para}\n\n{para}\n\n{para}"
    chunks = split_text_for_translation(long_text, max_chars=500)
    assert len(chunks) >= 3
    assert all(len(c) <= 500 for c in chunks)


def test_fallback_activates_on_primary_exception_and_silent_noop() -> None:
    svc_err = TranslationService(
        primary=_FailingPrimaryBackend(),
        fallback=_StubFallbackBackend(),
        enable_fallback=True,
    )
    res_err = svc_err.translate("Phòng rất đẹp.", src="vi", dest="en")
    assert res_err.used_fallback is True
    assert res_err.provider == "stub_local_opus_mt"
    assert res_err.actually_translated is True
    assert "HTTP 429" in (res_err.fallback_reason or "")

    svc_noop = TranslationService(
        primary=_NoOpPrimaryBackend(),
        fallback=_StubFallbackBackend(),
        enable_fallback=True,
    )
    res_noop = svc_noop.translate("Phòng rất đẹp.", src="vi", dest="en")
    assert res_noop.used_fallback is True
    assert res_noop.translated_text == "Translated to English by fallback."
    assert res_noop.actually_translated is True


def test_passthrough_when_source_equals_dest() -> None:
    svc = TranslationService(primary=_FailingPrimaryBackend(), enable_fallback=False)
    res = svc.translate("Đà Nẵng rất đẹp.", src="vi", dest="vi")
    assert res.provider == "passthrough"
    assert res.translated_text == "Đà Nẵng rất đẹp."
    assert res.actually_translated is False


def test_cloud_translation_unconfigured_status_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_TRANSLATE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)

    status = get_cloud_translation_config_status()
    assert status["ready"] is False

    svc = TranslationService(primary=GoogleCloudTranslationBackend(), enable_fallback=False)
    with pytest.raises(TranslationError):
        svc.translate("Hello", src="en", dest="vi")


def test_live_googletrans_vi_en_and_language_detection() -> None:
    vi_sentence = "Phòng hướng biển rất sạch sẽ và nhân viên lễ tân thân thiện."
    en_sentence = "The breakfast buffet was overpriced and the Wi-Fi was very slow."

    det_vi = detect_language(vi_sentence)
    det_en = detect_language(en_sentence)
    assert det_vi.lang == "vi"
    assert det_en.lang == "en"

    res_ve = translate_with_metadata(vi_sentence, src="vi", dest="en")
    assert res_ve.actually_translated is True
    assert res_ve.translated_text.lower() != vi_sentence.lower()
    assert any(word in res_ve.translated_text.lower() for word in ("room", "clean", "friendly", "staff"))

    tr_ev = translate_text(en_sentence, src="en", dest="vi")
    assert tr_ev.lower() != en_sentence.lower()
    assert any(word in tr_ev.lower() for word in ("bữa sáng", "wi-fi", "chậm", "đắt", "giá"))
