"""Kiểm thử tích hợp tiếng Việt cho MyTravelHelper (1 mô hình duy nhất mDeBERTa-v3)."""

from __future__ import annotations

import pytest

from src.config import (
    PRIMARY_MODEL_ID,
    SAMPLE_MULTILINGUAL_REQUESTS,
    SAMPLE_MULTILINGUAL_REVIEWS,
    SAMPLE_REVIEWS,
    SAMPLE_USER_REQUESTS,
)
from src.hub_explorer import get_model_catalog_table, get_translation_models_table, inspect_local_cache
from src.model_manager import ModelManager
from src.request_analyzer import TravelRequestAnalyzer
from src.review_analyzer import TravelReviewAnalyzer


@pytest.fixture(scope="module")
def shared_manager() -> ModelManager:
    """Nạp duy nhất 1 mô hình MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7."""
    return ModelManager(device=-1)


def test_single_model_catalog_and_cache() -> None:
    catalog = get_model_catalog_table()
    assert len(catalog) == 1
    assert catalog.iloc[0]["Tên mô hình (Repo ID)"] == PRIMARY_MODEL_ID

    cache_df = inspect_local_cache()
    assert len(cache_df) == 1
    assert cache_df.iloc[0]["repo_id"] == PRIMARY_MODEL_ID


def test_vietnamese_mixed_review_absa_and_topics(shared_manager: ModelManager) -> None:
    analyzer = TravelReviewAnalyzer(shared_manager)
    res = analyzer.analyze_review(
        SAMPLE_REVIEWS["Resort Đà Nẵng (Phòng/Nhân viên tốt, Giá buffet & Wi-Fi tệ)"]
    )

    assert res["language"] == "vi"
    assert res["overall"]["label"] == "MIXED"
    assert 1.0 <= res["overall"]["estimated_stars"] <= 5.0

    aspect_map = {a["aspect_key"]: a["sentiment"] for a in res["aspects"]}
    assert aspect_map["rooms"] == "POSITIVE"
    assert aspect_map["service"] == "POSITIVE"
    assert aspect_map["cleanliness"] == "POSITIVE"
    assert aspect_map["price"] == "NEGATIVE"
    assert aspect_map["food"] == "NEGATIVE"
    assert aspect_map["amenities"] == "NEGATIVE"

    topic_keys = {t["topic_key"] for t in res["detected_topics"]}
    assert {"accommodation_rooms", "pricing_value", "facilities_amenities"}.issubset(topic_keys)


def test_vietnamese_positive_and_negative_reviews(shared_manager: ModelManager) -> None:
    analyzer = TravelReviewAnalyzer(shared_manager)

    pos_res = analyzer.analyze_review(SAMPLE_REVIEWS["Homestay Hội An tuyệt vời (Tích cực)"])
    assert pos_res["overall"]["label"] == "POSITIVE"
    assert pos_res["overall"]["estimated_stars"] >= 4.0

    neg_res = analyzer.analyze_review(SAMPLE_REVIEWS["Trải nghiệm chuyến bay trễ gây thất vọng (Tiêu cực)"])
    assert neg_res["overall"]["label"] == "NEGATIVE"
    assert neg_res["overall"]["estimated_stars"] <= 2.2


def test_vietnamese_batch_review_analysis(shared_manager: ModelManager) -> None:
    analyzer = TravelReviewAnalyzer(shared_manager)
    batch = analyzer.analyze_batch(list(SAMPLE_REVIEWS.values())[:2])
    assert batch["review_count"] == 2
    assert not batch["reviews_df"].empty
    assert not batch["aspect_summary_df"].empty
    assert not batch["topic_summary_df"].empty


@pytest.mark.parametrize(
    ("preset_key", "expected_intent_key"),
    [
        ("Đặt vé máy bay khứ hồi", "flight_booking"),
        ("Đặt phòng khách sạn phố cổ Hà Nội", "hotel_booking"),
        ("Lên lịch trình tham quan & Ẩm thực Đà Lạt", "itinerary_planning"),
        ("Hủy đặt phòng khách sạn", "modify_cancel_booking"),
        ("Hỏi thủ tục Visa & Thời tiết Hàn Quốc", "travel_info_visa_weather"),
    ],
)
def test_vietnamese_request_intents_and_entities(
    shared_manager: ModelManager,
    preset_key: str,
    expected_intent_key: str,
) -> None:
    analyzer = TravelRequestAnalyzer(shared_manager)
    res = analyzer.analyze_request(SAMPLE_USER_REQUESTS[preset_key])
    assert res["primary_intent"]["intent_key"] == expected_intent_key
    assert len(res["entities"]) >= 2
    assert "Ý định chính" in res["assistant_brief"]


def test_vietnamese_flight_and_cancel_entities(shared_manager: ModelManager) -> None:
    analyzer = TravelRequestAnalyzer(shared_manager)

    flight = analyzer.analyze_request(SAMPLE_USER_REQUESTS["Đặt vé máy bay khứ hồi"])
    f_slots = flight["structured_slots"]
    assert any("Đà Nẵng" in loc for loc in f_slots["locations"])
    assert any("Vietnam Airlines" in org for org in f_slots["organizations"])
    assert any("3 triệu" in b for b in f_slots["budgets"])
    assert any("15/5" in d for d in f_slots["dates_durations"])

    cancel = analyzer.analyze_request(SAMPLE_USER_REQUESTS["Hủy đặt phòng khách sạn"])
    c_slots = cancel["structured_slots"]
    assert any("Nguyễn Văn An" in p for p in c_slots["persons"])
    assert any("Vinpearl" in o for o in c_slots["organizations"])
    assert any("Nha Trang" in l for l in c_slots["locations"])


def test_multilingual_english_review_and_request_via_translation(shared_manager: ModelManager) -> None:
    review_analyzer = TravelReviewAnalyzer(shared_manager)
    en_review = SAMPLE_MULTILINGUAL_REVIEWS["[English] Da Nang Beach Resort (Mixed Review)"]
    rev_res = review_analyzer.analyze_review(en_review, auto_translate=True)

    assert rev_res["language"] == "en"
    assert rev_res["was_translated_for_analysis"] is True
    assert rev_res["overall"]["label"] == "MIXED"
    asp_map = {a["aspect_key"]: a["sentiment"] for a in rev_res["aspects"]}
    assert asp_map.get("rooms") == "POSITIVE" or asp_map.get("cleanliness") == "POSITIVE"
    assert asp_map.get("amenities") == "NEGATIVE"

    req_analyzer = TravelRequestAnalyzer(shared_manager)
    en_req = SAMPLE_MULTILINGUAL_REQUESTS["[English] Round-trip Flight Booking"]
    req_res = req_analyzer.analyze_request(en_req, auto_translate=True)

    assert req_res["language"] == "en"
    assert req_res["was_translated_for_analysis"] is True
    assert req_res["primary_intent"]["intent_key"] == "flight_booking"
    assert req_res["localized_assistant_brief"] is not None
    assert len(req_res["entities"]) >= 2

    fb_table = get_translation_models_table()
    assert len(fb_table) == 2
