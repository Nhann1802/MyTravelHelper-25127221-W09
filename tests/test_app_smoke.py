"""Kiểm thử giao diện Streamlit đa ngôn ngữ bằng streamlit.testing.v1.AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_streamlit_app_renders_analyzes_and_swaps_translation() -> None:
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

    # Nhấn nút 'Dịch văn bản' ở Tab 3 (Anh <-> Việt)
    translate_btns = [b for b in at.button if "Dịch văn bản" in b.label]
    assert translate_btns, "Thiếu nút 'Dịch văn bản' trong Tab 3"
    translate_btns[0].click().run()
    assert not at.exception
    assert "last_translation_result" in at.session_state
    assert at.session_state["last_translation_result"].actually_translated is True

    # Nhấn nút 'Đảo chiều' ở Tab 3 và kiểm tra chiều dịch đã đảo từ vi->en thành en->vi
    prev_src = at.session_state["tr_src"]
    prev_dest = at.session_state["tr_dest"]
    swap_btns = [b for b in at.button if "Đảo chiều" in b.label]
    assert swap_btns, "Thiếu nút 'Đảo chiều' trong Tab 3"
    swap_btns[0].click().run()
    assert not at.exception
    assert at.session_state["tr_src"] == prev_dest
    assert at.session_state["tr_dest"] == prev_src
    assert len(at.metric) >= 6
