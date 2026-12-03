"""Kiểm tra dữ liệu đầu vào và tách mệnh đề tiếng Việt cho MyTravelHelper."""

from __future__ import annotations

import math
import re


class ValidationError(ValueError):
    """Ngoại lệ khi văn bản hoặc tham số cấu hình không hợp lệ."""


_WHITESPACE_RE = re.compile(r"\s+")

# Tách câu và các từ nối tương phản tiếng Việt
_PRIMARY_CLAUSE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+(?:(?:tuy nhiên|nhưng mà|nhưng|mặc dù|dù vậy|tiếc là|đáng tiếc là|ngược lại|bù lại)\b[\s,]*)*"
    r"|;\s*"
    r"|,\s*(?:tuy nhiên|nhưng mà|nhưng|mặc dù|dù vậy|dù|tiếc là|đáng tiếc là|ngược lại|bù lại|chỉ có điều|trừ việc)\b[\s,]*"
    r"|\s+(?:tuy nhiên|nhưng mà|nhưng|mặc dù|dù vậy|tiếc là|đáng tiếc là|ngược lại|bù lại|chỉ có điều)\b[\s,]*",
    flags=re.IGNORECASE,
)

# Tách các mệnh đề song song khi xuất hiện chủ ngữ/khía cạnh du lịch mới
_SECONDARY_AND_SPLIT_RE = re.compile(
    r",\s*(?:và|còn)\s+(?=(?:nhân viên|lễ tân|chủ nhà|phòng|giường|đồ ăn|thức ăn|bữa sáng|buffet|"
    r"nhà hàng|giá|mức giá|chi phí|mạng|wifi|wi-fi|hồ bơi|bể bơi|vị trí|nhà vệ sinh|phòng tắm|"
    r"khăn tắm|thang máy|hãng|chuyến bay|gợi ý|kiểm tra|thời tiết)\b)"
    r"|\s+(?:và|mà)\s+(?=(?:mạng\s+wifi|mạng\s+wi-fi|nhân viên|lễ tân|bữa sáng|đồ ăn|"
    r"nhà vệ sinh|thang máy|hãng\s+còn|mức giá|giá cả|thời tiết|kiểm tra)\b)",
    flags=re.IGNORECASE,
)

# Tách các mệnh đề độc lập phân tách bằng dấu phẩy
_COMMA_SUBJECT_SPLIT_RE = re.compile(
    r",\s+(?=(?:nhân viên|lễ tân|chủ nhà|bữa sáng|đồ ăn|phòng ốc|chỗ ngồi|khăn tắm|thang máy)\b)",
    flags=re.IGNORECASE,
)


def validate_text_input(
    text: str | None,
    *,
    field_name: str = "Văn bản đầu vào",
    min_length: int = 3,
    max_length: int = 5000,
) -> str:
    """Chuẩn hóa và kiểm tra độ dài văn bản tiếng Việt trước khi suy luận."""
    if text is None or not isinstance(text, str):
        raise ValidationError(f"{field_name} phải là một chuỗi văn bản hợp lệ.")

    cleaned = _WHITESPACE_RE.sub(" ", text).strip()
    if not cleaned:
        raise ValidationError(f"{field_name} không được để trống.")
    if len(cleaned) < min_length:
        raise ValidationError(
            f"{field_name} cần tối thiểu {min_length} ký tự (hiện có {len(cleaned)})."
        )
    if len(cleaned) > max_length:
        raise ValidationError(
            f"{field_name} không được vượt quá {max_length} ký tự (hiện có {len(cleaned)})."
        )
    return cleaned


def validate_threshold(value: float, *, name: str = "ngưỡng") -> float:
    """Đảm bảo ngưỡng xác suất nằm trong đoạn [0.0, 1.0]."""
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} phải là giá trị số.") from exc

    if not math.isfinite(numeric) or not (0.0 <= numeric <= 1.0):
        raise ValidationError(f"{name} phải nằm trong khoảng [0.0, 1.0] (nhận được {value}).")
    return numeric


def segment_into_clauses(text: str) -> list[str]:
    """Tách bài đánh giá hoặc yêu cầu tiếng Việt thành các mệnh đề đánh giá độc lập."""
    normalized = validate_text_input(text, min_length=1, max_length=10000)

    stage1 = [part.strip(" ,;-") for part in _PRIMARY_CLAUSE_SPLIT_RE.split(normalized) if part.strip(" ,;-")]
    stage2: list[str] = []
    for part in stage1:
        subparts = [p.strip(" ,;-") for p in _SECONDARY_AND_SPLIT_RE.split(part) if p.strip(" ,;-")]
        stage2.extend(subparts)

    clauses: list[str] = []
    for part in stage2:
        subparts = [p.strip(" ,;-") for p in _COMMA_SUBJECT_SPLIT_RE.split(part) if p.strip(" ,;-")]
        for sub in subparts:
            if len(sub) >= 4:
                clauses.append(sub)

    return clauses if clauses else [normalized]
