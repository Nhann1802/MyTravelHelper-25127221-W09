"""Kiểm thử giao diện Streamlit tiếng Việt bằng streamlit.testing.v1.AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_streamlit_app_renders_and_analyzes() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    assert not at.exception

    # Nhấn nút 'Phân tích Đánh giá' ở Tab 1
    review_btns = [b for b in at.button if "Phân tích Đánh giá" in b.label]
    assert review_btns, "Thiếu nút 'Phân tích Đánh giá' trong app.py"
    review_btns[0].click().run()
    assert not at.exception

    # Nhấn nút 'Phân tích Yêu cầu' ở Tab 2
    request_btns = [b for b in at.button if "Phân tích Yêu cầu" in b.label]
    assert request_btns, "Thiếu nút 'Phân tích Yêu cầu' trong app.py"
    request_btns[0].click().run()
    assert not at.exception
    assert len(at.metric) >= 6
