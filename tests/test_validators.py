"""Kiểm thử đơn vị cho bộ kiểm tra đầu vào và tách mệnh đề tiếng Việt."""

import pytest

from src.validators import ValidationError, segment_into_clauses, validate_text_input, validate_threshold


def test_validate_text_input_normalizes_whitespace() -> None:
    assert validate_text_input("   Khách   sạn \n ở  Đà Nẵng!  ") == "Khách sạn ở Đà Nẵng!"


@pytest.mark.parametrize("bad_input", [None, "", "   ", "ok"])
def test_validate_text_input_rejects_empty_or_short(bad_input) -> None:
    with pytest.raises(ValidationError):
        validate_text_input(bad_input, min_length=3)


def test_validate_text_input_rejects_overlong() -> None:
    with pytest.raises(ValidationError):
        validate_text_input("a" * 5001, max_length=5000)


def test_validate_threshold_bounds() -> None:
    assert validate_threshold(0.25) == 0.25
    with pytest.raises(ValidationError):
        validate_threshold(-0.1)
    with pytest.raises(ValidationError):
        validate_threshold(1.5)
    with pytest.raises(ValidationError):
        validate_threshold(float("nan"))


def test_segment_into_clauses_splits_vietnamese_contrastive_reviews() -> None:
    review_vi = (
        "Phòng hướng biển cực kỳ sạch sẽ và rộng rãi, nhân viên lễ tân rất thân thiện. "
        "Tuy nhiên, bữa sáng buffet quá đắt đỏ, và mạng Wi-Fi trong phòng thì cực kỳ chậm."
    )
    clauses = segment_into_clauses(review_vi)
    assert len(clauses) == 4
    assert any("sạch sẽ" in c for c in clauses)
    assert any("nhân viên" in c for c in clauses)
    assert any("buffet" in c for c in clauses)
    assert any("Wi-Fi" in c for c in clauses)
