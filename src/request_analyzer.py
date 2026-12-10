"""Phân loại ý định (mDeBERTa-v3) và trích xuất thực thể du lịch đa ngôn ngữ (hỗ trợ Tiếng Việt & Tiếng Anh)."""

from __future__ import annotations

import re
import time
from typing import Any

import pandas as pd

from src.config import USER_INTENTS
from src.model_manager import ModelManager
from src.translator import TranslationService, get_translation_service
from src.validators import segment_into_clauses, validate_text_input

# Tên riêng viết hoa tiếng Việt (ví dụ: Nguyễn Văn An, Đà Nẵng, Vinpearl Resort)
_VI_CAP_WORD = r"(?:[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝĂĐĨŨƠƯẠ-Ỹ][a-zàáâãèéêìíòóôõùúýăđĩũơưạ-ỹ]+)"

_ORG_PATTERN = re.compile(
    r"(?:"
    r"\b(?:Vietnam\s+Airlines|Vietjet(?:\s+Air)?|Bamboo\s+Airways|Vietravel\s+Airlines|Pacific\s+Airlines|"
    r"Singapore\s+Airlines|Japan\s+Airlines|Korean\s+Air|AirAsia|Emirates|Qatar\s+Airways)\b"
    r"|\b(?:Vinpearl(?:\s+Resort(?:\s*&\s*Spa)?)?|InterContinental|Marriott|Novotel|Sheraton|Hilton|"
    r"Pullman|Melia|Furama|JW\s+Marriott|Sofitel|Sun\s+World|Mường\s+Thanh|Flamingo)"
    r"(?:\s+" + _VI_CAP_WORD + r"){0,3}"
    r")",
    flags=re.IGNORECASE,
)

_PERSON_PATTERN = re.compile(
    r"(?:(?:tên|hành\s+khách|khách\s+hàng|dưới\s+tên|ông|bà|anh|chị)\s+)"
    r"(" + _VI_CAP_WORD + r"(?:\s+" + _VI_CAP_WORD + r"){1,3})",
)

_KNOWN_LOCATIONS_PATTERN = re.compile(
    r"(?:"
    r"TP\.\s*Hồ\s+Chí\s+Minh|Thành\s+phố\s+Hồ\s+Chí\s+Minh|TP\.?\s*HCM|Sài\s+Gòn|Ho\s+Chi\s+Minh\s+City|"
    r"Hà\s+Nội|Hanoi|Đà\s+Nẵng|Da\s+Nang|Đà\s+Lạt|Da\s+Lat|Nha\s+Trang|Phú\s+Quốc|Phu\s+Quoc|"
    r"Hội\s+An|Hoi\s+An|Huế|Hạ\s+Long|Sapa|Sa\s+Pa|"
    r"Vũng\s+Tàu|Cần\s+Thơ|Quy\s+Nhơn|Ninh\s+Bình|Phan\s+Thiết|Mũi\s+Né|Côn\s+Đảo|Phố\s+Cổ|Quận\s+\d+|"
    r"Việt\s+Nam|Vietnam|Hàn\s+Quốc|Seoul|Busan|Jeju|Nhật\s+Bản|Tokyo|Kyoto|Osaka|Thái\s+Lan|Bangkok|Phuket|"
    r"Singapore|Malaysia|Kuala\s+Lumpur|Đài\s+Loan|Đài\s+Bắc|Trung\s+Quốc|Pháp|Paris|Anh|London|Mỹ|Úc"
    r")",
    flags=re.IGNORECASE,
)

_CONTEXT_LOC_PATTERN = re.compile(
    r"(?:(?:tại|ở|từ|đi|đến|gần)\s+)"
    r"(" + _VI_CAP_WORD + r"(?:\s+" + _VI_CAP_WORD + r"){0,3})",
)

_DATE_DURATION_RE = re.compile(
    r"(?:"
    r"(?:từ\s+ngày\s+|ngày\s+)\d{1,2}\s+tháng\s+\d{1,2}(?:\s+năm\s+\d{4})?(?:\s*(?:đến|tới|-|–)\s*(?:ngày\s+)?\d{1,2}\s+tháng\s+\d{1,2}(?:\s+năm\s+\d{4})?)?"
    r"|(?:từ\s+ngày\s+|ngày\s+)\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?(?:\s*(?:đến|tới|-|–)\s*(?:ngày\s+)?\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?)?"
    r"|\b\d+\s*ngày(?:\s+\d+\s*đêm)?\b"
    r"|\b\d+\s*đêm\b"
    r"|\btháng\s+\d{1,2}(?:\s+năm\s+\d{4})?\b"
    r"|\b(?:thứ\s+(?:Hai|Ba|Tư|Năm|Sáu|Bảy)|Chủ\s+nhật)\s+(?:tuần\s+sau|tuần\s+tới|tuần\s+này)\b"
    r"|\b(?:tuần\s+sau|tuần\s+tới|cuối\s+tuần\s+này|ngày\s+mai|tối\s+nay|mùa\s+(?:xuân|hè|thu|đông))\b"
    r"|\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b"
    r")",
    flags=re.IGNORECASE,
)

_BUDGET_PRICE_RE = re.compile(
    r"(?:(?:dưới|khoảng|tầm|tối\s+đa|trên)\s+)?"
    r"(?:"
    r"\b\d[\d.,]*\s*(?:triệu(?:\s+đồng|\s+VNĐ|\s+VND)?|tr(?:\s*đồng)?|nghìn|ngàn|k)\b(?:\s*(?:/đêm|mỗi\s+đêm|một\s+đêm|/người))?"
    r"|\b\d[\d.,]*\s*(?:VNĐ|VND|USD|đô\s+la(?:\s+Mỹ)?|đồng)\b(?:\s*(?:/đêm|mỗi\s+đêm|một\s+đêm|/người))?"
    r"|[$€£¥]\s?\d[\d.,]*(?:\s*(?:/đêm|mỗi\s+đêm|một\s+đêm))?"
    r")",
    flags=re.IGNORECASE,
)

_PARTY_TRIP_RE = re.compile(
    r"(?:"
    r"\b\d+\s+(?:người\s+lớn|trẻ\s+em|khách|người|hành\s+khách)\b"
    r"|\b(?:gia\s+đình\s+\d+\s+người|cặp\s+đôi|đi\s+một\s+mình|trăng\s+mật)\b"
    r"|\b(?:khứ\s+hồi|một\s+chiều|bay\s+thẳng)\b"
    r"|\b(?:khách\s+sạn\s+yên\s+tĩnh|khách\s+sạn\s+boutique|phòng\s+đôi|phòng\s+đơn|phòng\s+hướng\s+biển)\b"
    r")",
    flags=re.IGNORECASE,
)

_CANCEL_CUES_RE = re.compile(
    r"(?<!\w)(?:hủy|hủy\s+đặt\s+phòng|hủy\s+phòng|hủy\s+vé|hoàn\s+tiền|đổi\s+lịch|thay\s+đổi\s+đặt\s+phòng)(?!\w)",
    flags=re.IGNORECASE,
)


def extract_vietnamese_travel_entities(source_text: str) -> list[dict[str, Any]]:
    """Trích xuất thực thể du lịch tiếng Việt (ORG, PER, LOC, BUDGET, DATE, TRIP_SPEC)."""
    entities: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os or s >= oe) for os, oe in occupied)

    def _add(start: int, end: int, group: str, category: str, color: str, confidence: float) -> None:
        span_text = source_text[start:end].strip(" ,.;:")
        if len(span_text) < 2 or _overlaps(start, end):
            return
        occupied.append((start, end))
        entities.append(
            {
                "text": span_text,
                "entity_group": group,
                "category": category,
                "confidence": confidence,
                "start": start,
                "end": end,
                "source": "vi-travel-entity-extractor",
                "color": color,
            }
        )

    # 1. Tổ chức / Hãng bay / Khách sạn / Resort
    for m in _ORG_PATTERN.finditer(source_text):
        _add(m.start(), m.end(), "ORG", "Hãng bay / Khách sạn / Tổ chức", "#8B5CF6", 0.96)

    # 2. Tên hành khách / Cá nhân
    for m in _PERSON_PATTERN.finditer(source_text):
        _add(m.start(1), m.end(1), "PER", "Hành khách / Cá nhân", "#EC4899", 0.94)

    # 3. Địa điểm / Thành phố / Quốc gia / Danh thắng
    for m in _KNOWN_LOCATIONS_PATTERN.finditer(source_text):
        _add(m.start(), m.end(), "LOC", "Địa điểm / Điểm đến", "#0EA5E9", 0.97)
    for m in _CONTEXT_LOC_PATTERN.finditer(source_text):
        _add(m.start(1), m.end(1), "LOC", "Địa điểm / Điểm đến", "#0EA5E9", 0.88)

    # 4. Ngân sách / Giá tiền
    for m in _BUDGET_PRICE_RE.finditer(source_text):
        _add(m.start(), m.end(), "BUDGET", "Ngân sách / Giá", "#10B981", 0.95)

    # 5. Ngày tháng / Thời lượng / Mùa
    for m in _DATE_DURATION_RE.finditer(source_text):
        _add(m.start(), m.end(), "DATE", "Ngày / Thời lượng", "#F97316", 0.95)

    # 6. Số khách / Yêu cầu chuyến đi
    for m in _PARTY_TRIP_RE.finditer(source_text):
        _add(m.start(), m.end(), "TRIP_SPEC", "Số khách / Yêu cầu chuyến", "#14B8A6", 0.94)

    entities.sort(key=lambda e: e["start"])
    return entities


class TravelRequestAnalyzer:
    """Phân loại ý định bằng mDeBERTa-v3 và trích xuất thực thể du lịch đa ngôn ngữ."""

    def __init__(
        self,
        model_manager: ModelManager | None = None,
        translator: TranslationService | None = None,
    ) -> None:
        self.models = model_manager or ModelManager()
        self.translator = translator or get_translation_service()

    def analyze_request(
        self,
        request_text: str,
        *,
        secondary_intent_threshold: float = 0.20,
        source_lang: str = "auto",
        auto_translate: bool = True,
        include_bilingual_translation: bool = False,
    ) -> dict[str, Any]:
        """Phân loại ý định chính/phụ và trích xuất thực thể từ yêu cầu tiếng Việt / đa ngôn ngữ."""
        cleaned = validate_text_input(request_text, field_name="Yêu cầu du lịch", min_length=4)
        t0 = time.perf_counter()

        # 0. Lớp dịch máy tách biệt (src/translator.py)
        detected_lang = source_lang if source_lang != "auto" else "vi"
        lang_confidence: float | None = None
        analysis_text = cleaned
        was_translated = False
        bilingual_text: str | None = None
        bilingual_target = "en"
        translation_meta: dict[str, Any] | None = None

        if auto_translate:
            det = self.translator.detect_language(cleaned) if source_lang == "auto" else None
            detected_lang = det.lang if det is not None else source_lang
            lang_confidence = det.confidence if det is not None else None

            if detected_lang != "vi":
                tr_res = self.translator.translate(cleaned, src=detected_lang, dest="vi")
                analysis_text = tr_res.translated_text
                was_translated = True
                bilingual_text = tr_res.translated_text
                bilingual_target = "vi"
                translation_meta = tr_res.to_dict()
            elif include_bilingual_translation:
                try:
                    tr_en = self.translator.translate(cleaned, src="vi", dest="en")
                    bilingual_text = tr_en.translated_text
                    bilingual_target = "en"
                    translation_meta = tr_en.to_dict()
                except Exception as exc:
                    translation_meta = {"error": str(exc), "provider": self.translator.primary.name}

        zs_pipe = self.models.zero_shot

        # 1. Phân loại ý định Zero-Shot (MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7)
        hypo_to_spec = {spec.nli_hypothesis: spec for spec in USER_INTENTS}
        candidate_hypos = list(hypo_to_spec.keys())
        intent_template = "Khách du lịch muốn được hỗ trợ {}."

        zs_full = zs_pipe(
            analysis_text,
            candidate_labels=candidate_hypos,
            multi_label=False,
            hypothesis_template=intent_template,
        )
        intent_scores: dict[str, float] = {
            hypo_to_spec[h].key: float(sc)
            for h, sc in zip(zs_full["labels"], zs_full["scores"])
        }

        # Hỗ trợ câu yêu cầu ghép nhiều ý định (vd: Lên lịch trình + Gợi ý quán ăn)
        clauses = segment_into_clauses(analysis_text)
        if len(clauses) > 1:
            zs_clauses = zs_pipe(
                clauses,
                candidate_labels=candidate_hypos,
                multi_label=False,
                hypothesis_template=intent_template,
            )
            if isinstance(zs_clauses, dict):
                zs_clauses = [zs_clauses]
            for idx_cl, zs_cl in enumerate(zs_clauses):
                top_key = hypo_to_spec[zs_cl["labels"][0]].key
                top_sc = float(zs_cl["scores"][0])
                weight = 1.05 if idx_cl == 0 else 0.80
                intent_scores[top_key] = max(intent_scores[top_key], round(weight * top_sc, 4))

        # Hiệu chỉnh nhẹ với từ khóa hành động du lịch (ưu tiên mệnh đề mở đầu)
        lowered_req = analysis_text.lower()
        lead_clause = clauses[0].lower() if clauses else lowered_req
        for spec in USER_INTENTS:
            kw_matches = [
                kw for kw in spec.keywords
                if re.search(r"(?<!\w)" + re.escape(kw.lower()) + r"(?!\w)", lowered_req)
            ]
            if kw_matches:
                in_lead = any(
                    re.search(r"(?<!\w)" + re.escape(kw.lower()) + r"(?!\w)", lead_clause)
                    for kw in kw_matches
                )
                lead_boost = 0.15 if (in_lead and len(clauses) > 1) else 0.0
                bonus = min(0.50, 0.22 + 0.06 * (len(kw_matches) - 1) + lead_boost)
                intent_scores[spec.key] = intent_scores.get(spec.key, 0.0) + bonus

        if _CANCEL_CUES_RE.search(analysis_text):
            intent_scores["modify_cancel_booking"] = intent_scores.get("modify_cancel_booking", 0.0) + 0.55

        total_score = sum(intent_scores.values()) or 1.0
        intent_rows: list[dict[str, Any]] = []
        for spec in USER_INTENTS:
            norm_prob = intent_scores[spec.key] / total_score
            intent_rows.append(
                {
                    "intent_key": spec.key,
                    "intent_label": spec.label,
                    "icon": spec.icon,
                    "confidence": round(norm_prob, 4),
                    "raw_score": round(intent_scores[spec.key], 4),
                    "assistant_action": spec.assistant_action,
                }
            )
        intent_rows.sort(key=lambda r: -r["confidence"])

        primary_intent = intent_rows[0]
        secondary_intents = [
            r for r in intent_rows[1:] if r["confidence"] >= secondary_intent_threshold
        ]

        # 2. Trích xuất thực thể du lịch
        all_entities = extract_vietnamese_travel_entities(analysis_text)
        grouped_slots = {
            "locations": [e["text"] for e in all_entities if e["entity_group"] == "LOC"],
            "organizations": [e["text"] for e in all_entities if e["entity_group"] == "ORG"],
            "persons": [e["text"] for e in all_entities if e["entity_group"] == "PER"],
            "dates_durations": [e["text"] for e in all_entities if e["entity_group"] == "DATE"],
            "budgets": [e["text"] for e in all_entities if e["entity_group"] == "BUDGET"],
            "trip_specs": [e["text"] for e in all_entities if e["entity_group"] == "TRIP_SPEC"],
        }

        assistant_reply = self._build_assistant_brief(primary_intent, secondary_intents, grouped_slots)
        localized_reply: str | None = None
        if auto_translate and detected_lang != "vi":
            try:
                localized_reply = self.translator.translate(
                    assistant_reply, src="vi", dest=detected_lang
                ).translated_text
            except Exception:
                localized_reply = None

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "text": cleaned,
            "analysis_text": analysis_text,
            "language": detected_lang,
            "language_confidence": lang_confidence,
            "was_translated_for_analysis": was_translated,
            "bilingual_translation": bilingual_text,
            "bilingual_target_lang": bilingual_target,
            "translation_meta": translation_meta,
            "primary_intent": primary_intent,
            "secondary_intents": secondary_intents,
            "intents": intent_rows,
            "intents_df": pd.DataFrame(intent_rows),
            "entities": all_entities,
            "entities_df": pd.DataFrame(all_entities),
            "structured_slots": grouped_slots,
            "assistant_brief": assistant_reply,
            "localized_assistant_brief": localized_reply,
            "latency_ms": elapsed_ms,
        }

    @staticmethod
    def _build_assistant_brief(
        primary_intent: dict[str, Any],
        secondary_intents: list[dict[str, Any]],
        slots: dict[str, list[str]],
    ) -> str:
        """Tổng hợp đề xuất hành động tiếng Việt từ ý định và thực thể đã trích xuất."""
        parts = [
            f"Ý định chính: {primary_intent['icon']} {primary_intent['intent_label']} "
            f"(độ tin cậy {primary_intent['confidence'] * 100:.1f}%)."
        ]
        if secondary_intents:
            sec_names = ", ".join(f"{s['icon']} {s['intent_label']}" for s in secondary_intents)
            parts.append(f"Ý định phụ: {sec_names}.")

        highlights = []
        if slots["locations"]:
            highlights.append(f"Địa điểm: {', '.join(slots['locations'])}")
        if slots["organizations"]:
            highlights.append(f"Hãng/Khách sạn: {', '.join(slots['organizations'])}")
        if slots["persons"]:
            highlights.append(f"Hành khách: {', '.join(slots['persons'])}")
        if slots["dates_durations"]:
            highlights.append(f"Thời gian: {', '.join(slots['dates_durations'])}")
        if slots["budgets"]:
            highlights.append(f"Ngân sách: {', '.join(slots['budgets'])}")
        if slots["trip_specs"]:
            highlights.append(f"Yêu cầu: {', '.join(slots['trip_specs'])}")

        if highlights:
            parts.append("Thông tin trích xuất -> " + " | ".join(highlights) + ".")
        parts.append(f"Hành động đề xuất: {primary_intent['assistant_action']}")
        return " ".join(parts)
