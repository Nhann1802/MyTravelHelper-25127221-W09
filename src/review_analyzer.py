"""Phân tích cảm xúc, cảm xúc theo khía cạnh (ABSA) và phát hiện chủ đề đánh giá du lịch đa ngôn ngữ."""

from __future__ import annotations

import re
import time
from typing import Any

import pandas as pd

from src.config import REVIEW_TOPICS, TRAVEL_ASPECTS
from src.model_manager import ModelManager
from src.translator import TranslationService, get_translation_service
from src.validators import segment_into_clauses, validate_text_input, validate_threshold

_ASPECT_TO_TOPIC_KEY: dict[str, str] = {
    "rooms": "accommodation_rooms",
    "food": "food_dining",
    "service": "customer_service",
    "price": "pricing_value",
    "location": "location_transit",
    "cleanliness": "cleanliness_hygiene",
    "amenities": "facilities_amenities",
    "transportation": "flights_transfers",
}

_SENTIMENT_LABELS = [
    "tích cực, hài lòng",
    "tiêu cực, phàn nàn",
    "trung lập, chỉ nêu thông tin",
]


def _contains_keyword(text: str, keywords: tuple[str, ...]) -> list[str]:
    """Tìm từ khóa tiếng Việt theo ranh giới từ Unicode."""
    lowered = text.lower()
    hits: list[str] = []
    for kw in keywords:
        pattern = r"(?<!\w)" + re.escape(kw.lower()) + r"(?!\w)"
        if re.search(pattern, lowered):
            hits.append(kw)
    return hits


def _parse_nli_sentiment(zs_result: dict[str, Any]) -> dict[str, Any]:
    """Chuyển kết quả Zero-Shot NLI của mDeBERTa-v3 thành nhãn cảm xúc và điểm cực tính."""
    score_map = dict(zip(zs_result["labels"], zs_result["scores"]))
    pos_prob = float(score_map.get(_SENTIMENT_LABELS[0], 0.0))
    neg_prob = float(score_map.get(_SENTIMENT_LABELS[1], 0.0))
    neu_prob = float(score_map.get(_SENTIMENT_LABELS[2], 0.0))

    top_label_text = str(zs_result["labels"][0])
    top_score = float(zs_result["scores"][0])

    # Mệnh đề chỉ nêu thông tin khách quan (độ tin cậy < 0.45 hoặc nhãn trung lập)
    if top_label_text == _SENTIMENT_LABELS[2] or top_score < 0.45:
        label = "NEUTRAL"
        signed = 0.0
    elif top_label_text == _SENTIMENT_LABELS[0]:
        label = "POSITIVE"
        signed = pos_prob
    else:
        label = "NEGATIVE"
        signed = -neg_prob

    return {
        "label": label,
        "confidence": round(top_score, 4),
        "signed_score": round(signed, 4),
        "positive_prob": round(pos_prob, 4),
        "negative_prob": round(neg_prob, 4),
        "neutral_prob": round(neu_prob, 4),
    }


class TravelReviewAnalyzer:
    """Phân tích đánh giá du lịch đa ngôn ngữ (dịch tách lớp qua src/translator.py + mDeBERTa-v3)."""

    def __init__(
        self,
        model_manager: ModelManager | None = None,
        translator: TranslationService | None = None,
    ) -> None:
        self.models = model_manager or ModelManager()
        self.translator = translator or get_translation_service()

    def analyze_review(
        self,
        review_text: str,
        *,
        aspect_threshold: float = 0.28,
        topic_threshold: float = 0.22,
        source_lang: str = "auto",
        auto_translate: bool = True,
        include_bilingual_translation: bool = False,
    ) -> dict[str, Any]:
        """Thực thi pipeline đầy đủ: Phát hiện ngôn ngữ & Dịch -> Cảm xúc tổng thể + ABSA + Chủ đề."""
        cleaned = validate_text_input(review_text, field_name="Nội dung đánh giá", min_length=5)
        aspect_thresh = validate_threshold(aspect_threshold, name="aspect_threshold")
        topic_thresh = validate_threshold(topic_threshold, name="topic_threshold")

        t0 = time.perf_counter()

        # 0. Lớp dịch máy tách biệt (src/translator.py) hỗ trợ đa ngôn ngữ Anh <-> Việt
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

        clauses = segment_into_clauses(analysis_text)
        zs_pipe = self.models.zero_shot

        # 1. Phân tích cảm xúc tổng thể & từng mệnh đề (Zero-Shot NLI trên mDeBERTa-v3)
        batch_texts = [analysis_text] + clauses
        sent_results = zs_pipe(
            batch_texts,
            candidate_labels=_SENTIMENT_LABELS,
            multi_label=False,
            hypothesis_template="Câu đánh giá này mang sắc thái {}.",
        )
        if isinstance(sent_results, dict):
            sent_results = [sent_results]

        doc_sent = _parse_nli_sentiment(sent_results[0])
        clause_records: list[dict[str, Any]] = []
        for idx, (clause, raw_c) in enumerate(zip(clauses, sent_results[1:]), start=1):
            c_sent = _parse_nli_sentiment(raw_c)
            clause_records.append(
                {
                    "clause_id": idx,
                    "clause": clause,
                    **c_sent,
                }
            )

        has_strong_pos = any(c["label"] == "POSITIVE" and c["confidence"] >= 0.50 for c in clause_records)
        has_strong_neg = any(c["label"] == "NEGATIVE" and c["confidence"] >= 0.50 for c in clause_records)

        evaluative_clauses = [c for c in clause_records if c["label"] in ("POSITIVE", "NEGATIVE")]
        avg_clause_signed = (
            sum(c["signed_score"] for c in evaluative_clauses) / len(evaluative_clauses)
            if evaluative_clauses
            else doc_sent["signed_score"]
        )
        blended_signed = round(0.25 * doc_sent["signed_score"] + 0.75 * avg_clause_signed, 4)

        if has_strong_pos and has_strong_neg:
            overall_label = "MIXED"
        elif abs(blended_signed) < 0.08 and doc_sent["label"] == "NEUTRAL":
            overall_label = "NEUTRAL"
        else:
            overall_label = "POSITIVE" if blended_signed >= 0 else "NEGATIVE"

        estimated_stars = round(max(1.0, min(5.0, 3.0 + 2.0 * blended_signed)), 1)

        # 2. Zero-Shot NLI cho 9 chủ đề du lịch (dùng chung nền cho ABSA)
        topic_nli_to_spec = {spec.nli_label: spec for spec in REVIEW_TOPICS}
        topic_nli_labels = list(topic_nli_to_spec.keys())

        doc_topics_raw = zs_pipe(
            analysis_text,
            candidate_labels=topic_nli_labels,
            multi_label=False,
            hypothesis_template="Đánh giá du lịch này nói về {}.",
        )
        topic_max_scores: dict[str, float] = {
            topic_nli_to_spec[lbl].key: float(sc)
            for lbl, sc in zip(doc_topics_raw["labels"], doc_topics_raw["scores"])
        }

        doc_aspect_nli: dict[str, float] = {
            asp_k: topic_max_scores.get(top_k, 0.0)
            for asp_k, top_k in _ASPECT_TO_TOPIC_KEY.items()
        }
        aspect_nli_to_spec = {spec.nli_label: spec for spec in TRAVEL_ASPECTS}
        aspect_nli_labels = list(aspect_nli_to_spec.keys())
        aspect_buckets: dict[str, list[dict[str, Any]]] = {spec.key: [] for spec in TRAVEL_ASPECTS}
        aspect_max_nli: dict[str, float] = dict(doc_aspect_nli)

        # 3. Phân tích cảm xúc theo khía cạnh (ABSA) trên các mệnh đề có cảm xúc
        clause_kw_map: list[dict[str, list[str]]] = []
        implicit_indices: list[int] = []
        for i, c_rec in enumerate(evaluative_clauses):
            clause_text = c_rec["clause"]
            per_spec_hits: dict[str, list[str]] = {}
            any_kw = False
            for spec in TRAVEL_ASPECTS:
                kw_hits = _contains_keyword(clause_text, spec.keywords)
                # Không quy nhầm "Wi-Fi trong phòng" hoặc "nhận phòng" vào chất lượng phòng ngủ
                if spec.key == "rooms" and kw_hits and re.search(
                    r"(?<!\w)(?:wi-fi|wifi|internet|mạng)(?!\w)", clause_text, re.I
                ):
                    if set(kw_hits).issubset({"phòng"}):
                        kw_hits = []
                if spec.key == "rooms" and kw_hits and re.search(
                    r"(?<!\w)(?:nhận\s+phòng|trả\s+phòng|đặt\s+phòng|check-in)(?!\w)",
                    clause_text,
                    re.I,
                ):
                    if set(kw_hits).issubset({"phòng"}):
                        kw_hits = []
                per_spec_hits[spec.key] = kw_hits
                if kw_hits:
                    any_kw = True
            clause_kw_map.append(per_spec_hits)
            if not any_kw:
                implicit_indices.append(i)

        clause_nli_list: list[dict[str, float]] = [dict(doc_aspect_nli) for _ in evaluative_clauses]
        if implicit_indices:
            imp_texts = [evaluative_clauses[i]["clause"] for i in implicit_indices]
            zs_imp = zs_pipe(
                imp_texts,
                candidate_labels=aspect_nli_labels,
                multi_label=False,
                hypothesis_template="Câu nhận xét du lịch này đánh giá về {}.",
            )
            if isinstance(zs_imp, dict):
                zs_imp = [zs_imp]
            for idx_pos, zs in zip(implicit_indices, zs_imp):
                sc_map = {
                    aspect_nli_to_spec[lbl].key: float(sc)
                    for lbl, sc in zip(zs["labels"], zs["scores"])
                }
                clause_nli_list[idx_pos] = sc_map
                for a_key, sc_val in sc_map.items():
                    if sc_val > aspect_max_nli[a_key]:
                        aspect_max_nli[a_key] = sc_val

        for c_rec, per_spec_hits, nli_scores in zip(evaluative_clauses, clause_kw_map, clause_nli_list):
            clause_text = c_rec["clause"]
            has_explicit_aspect = any(bool(v) for v in per_spec_hits.values())
            for spec in TRAVEL_ASPECTS:
                kw_hits = per_spec_hits[spec.key]
                if has_explicit_aspect and not kw_hits:
                    continue
                base_nli = nli_scores.get(spec.key, 0.0)
                relevance = min(0.99, base_nli + (0.48 if kw_hits else 0.0))

                if relevance >= aspect_thresh:
                    aspect_buckets[spec.key].append(
                        {
                            "clause": clause_text,
                            "relevance": round(relevance, 4),
                            "nli_score": round(base_nli, 4),
                            "matched_keywords": kw_hits,
                            "label": c_rec["label"],
                            "confidence": c_rec["confidence"],
                            "signed_score": c_rec["signed_score"],
                        }
                    )

        aspects_summary: list[dict[str, Any]] = []
        for spec in TRAVEL_ASPECTS:
            evidences = aspect_buckets[spec.key]
            if not evidences:
                continue

            pos_cnt = sum(1 for e in evidences if e["label"] == "POSITIVE")
            neg_cnt = sum(1 for e in evidences if e["label"] == "NEGATIVE")
            mean_signed = sum(e["signed_score"] for e in evidences) / len(evidences)
            mean_conf = sum(e["confidence"] for e in evidences) / len(evidences)
            max_rel = max(e["relevance"] for e in evidences)

            if pos_cnt > 0 and neg_cnt > 0:
                asp_sentiment = "MIXED"
            elif mean_signed >= 0:
                asp_sentiment = "POSITIVE"
            else:
                asp_sentiment = "NEGATIVE"

            aspects_summary.append(
                {
                    "aspect_key": spec.key,
                    "aspect_label": spec.label,
                    "icon": spec.icon,
                    "sentiment": asp_sentiment,
                    "signed_score": round(mean_signed, 4),
                    "confidence": round(mean_conf, 4),
                    "relevance": round(max_rel, 4),
                    "mentions": len(evidences),
                    "evidence": " | ".join(e["clause"] for e in evidences),
                }
            )

        aspects_summary.sort(key=lambda x: (-x["relevance"], -abs(x["signed_score"])))

        # 4. Tổng hợp phát hiện chủ đề du lịch
        for asp_k, max_sc in aspect_max_nli.items():
            mapped_topic = _ASPECT_TO_TOPIC_KEY.get(asp_k)
            if mapped_topic and max_sc > topic_max_scores.get(mapped_topic, 0.0):
                topic_max_scores[mapped_topic] = max_sc

        topic_rows: list[dict[str, Any]] = []
        for spec in REVIEW_TOPICS:
            kw_hits = _contains_keyword(analysis_text, spec.keywords)
            raw_nli = topic_max_scores.get(spec.key, 0.0)
            final_score = min(0.99, raw_nli + (0.25 if kw_hits else 0.0))
            detected = final_score >= topic_thresh
            topic_rows.append(
                {
                    "topic_key": spec.key,
                    "topic_label": spec.label,
                    "icon": spec.icon,
                    "score": round(final_score, 4),
                    "nli_score": round(raw_nli, 4),
                    "detected": detected,
                    "matched_terms": ", ".join(kw_hits[:4]) if kw_hits else "Suy luận ngữ nghĩa NLI",
                }
            )

        topic_rows.sort(key=lambda r: -r["score"])
        detected_topics = [r for r in topic_rows if r["detected"]]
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
            "overall": {
                "label": overall_label,
                "document_label": doc_sent["label"],
                "document_confidence": doc_sent["confidence"],
                "net_sentiment_score": blended_signed,
                "estimated_stars": estimated_stars,
                "positive_clauses": sum(1 for c in clause_records if c["label"] == "POSITIVE"),
                "negative_clauses": sum(1 for c in clause_records if c["label"] == "NEGATIVE"),
                "neutral_clauses": sum(1 for c in clause_records if c["label"] == "NEUTRAL"),
                "total_clauses": len(clause_records),
            },
            "clauses": clause_records,
            "aspects": aspects_summary,
            "aspects_df": pd.DataFrame(aspects_summary),
            "topics": topic_rows,
            "detected_topics": detected_topics,
            "topics_df": pd.DataFrame(topic_rows),
            "latency_ms": elapsed_ms,
        }

    def analyze_batch(
        self,
        reviews: list[str],
        *,
        aspect_threshold: float = 0.28,
        topic_threshold: float = 0.22,
        auto_translate: bool = True,
    ) -> dict[str, Any]:
        """Phân tích hàng loạt nhiều bài đánh giá du lịch đa ngôn ngữ (Tiếng Việt / Tiếng Anh / ...)."""
        valid_reviews = [r.strip() for r in reviews if isinstance(r, str) and len(r.strip()) >= 5]
        if not valid_reviews:
            raise ValueError("Danh sách phải có ít nhất 1 đánh giá hợp lệ (>= 5 ký tự).")

        results = [
            self.analyze_review(
                rev,
                aspect_threshold=aspect_threshold,
                topic_threshold=topic_threshold,
                auto_translate=auto_translate,
                include_bilingual_translation=False,
            )
            for rev in valid_reviews
        ]

        summary_rows = []
        aspect_agg: dict[str, dict[str, Any]] = {}
        topic_counts: dict[str, int] = {}

        for idx, res in enumerate(results, start=1):
            ov = res["overall"]
            summary_rows.append(
                {
                    "STT": idx,
                    "Ngôn ngữ": res["language"],
                    "Trích đoạn": res["text"][:80] + ("..." if len(res["text"]) > 80 else ""),
                    "Cảm xúc": ov["label"],
                    "Điểm cực tính": ov["net_sentiment_score"],
                    "Ước tính sao": ov["estimated_stars"],
                    "Khía cạnh": ", ".join(a["aspect_label"] for a in res["aspects"]) or "Không rõ",
                    "Chủ đề chính": res["topics"][0]["topic_label"] if res["topics"] else "N/A",
                }
            )
            for asp in res["aspects"]:
                key = asp["aspect_label"]
                bucket = aspect_agg.setdefault(
                    key, {"Khía cạnh": key, "Số lượt": 0, "positive": 0, "negative": 0, "mixed": 0, "scores": []}
                )
                bucket["Số lượt"] += 1
                sent_k = asp["sentiment"].lower()
                if sent_k in bucket:
                    bucket[sent_k] += 1
                bucket["scores"].append(asp["signed_score"])

            for top in res["detected_topics"]:
                t_lbl = top["topic_label"]
                topic_counts[t_lbl] = topic_counts.get(t_lbl, 0) + 1

        aspect_summary_rows = [
            {
                "Khía cạnh": b["Khía cạnh"],
                "Số đánh giá nhắc đến": b["Số lượt"],
                "Tích cực": b["positive"],
                "Tiêu cực": b["negative"],
                "Hỗn hợp": b["mixed"],
                "Điểm TB": round(sum(b["scores"]) / len(b["scores"]), 3),
            }
            for b in aspect_agg.values()
        ]
        aspect_summary_rows.sort(key=lambda r: -r["Số đánh giá nhắc đến"])

        topic_summary_rows = [
            {"Chủ đề": k, "Số đánh giá": v, "Tỷ lệ (%)": round(100.0 * v / len(results), 1)}
            for k, v in sorted(topic_counts.items(), key=lambda x: -x[1])
        ]

        return {
            "review_count": len(results),
            "avg_stars": round(sum(r["overall"]["estimated_stars"] for r in results) / len(results), 2),
            "reviews_df": pd.DataFrame(summary_rows),
            "aspect_summary_df": pd.DataFrame(aspect_summary_rows),
            "topic_summary_df": pd.DataFrame(topic_summary_rows),
            "individual_results": results,
        }
