"""MyTravelHelper — Trợ lý Du lịch AI Tiếng Việt sử dụng duy nhất mô hình mDeBERTa-v3 cục bộ."""

from __future__ import annotations

import html
import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import PRIMARY_MODEL_ID, SAMPLE_REVIEWS, SAMPLE_USER_REQUESTS
from src.hub_explorer import get_model_catalog_table, inspect_local_cache, search_hub_models
from src.model_manager import ModelManager
from src.request_analyzer import TravelRequestAnalyzer
from src.review_analyzer import TravelReviewAnalyzer
from src.validators import ValidationError

st.set_page_config(
    page_title="MyTravelHelper — Trợ lý Du lịch AI Tiếng Việt",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #0D9488 100%);
        color: #F8FAFC;
        padding: 1.5rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.14);
    }
    .hero-card h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.9rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .hero-card p {
        margin: 0;
        font-size: 0.98rem;
        opacity: 0.92;
    }
    .topic-pill {
        display: inline-block;
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        border-radius: 999px;
        padding: 0.28rem 0.75rem;
        margin: 0.2rem 0.25rem 0.2rem 0;
        font-size: 0.86rem;
        font-weight: 600;
    }
    .entity-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        line-height: 2.0;
        font-size: 1.02rem;
        color: #0F172A;
    }
    .assistant-brief {
        background: #F0FDFA;
        border-left: 4px solid #0D9488;
        padding: 0.9rem 1.1rem;
        border-radius: 8px;
        color: #134E4A;
        font-size: 0.95rem;
        margin: 0.7rem 0 1rem 0;
    }
</style>
"""


@st.cache_resource(show_spinner="Đang tải mô hình mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 trên CPU...")
def get_cached_model_manager() -> ModelManager:
    """Nạp duy nhất 1 lần mô hình mDeBERTa-v3 (~532 MB) nhờ @st.cache_resource."""
    manager = ModelManager(device=-1)
    manager.preload_all()
    return manager


def render_highlighted_entities_html(text: str, entities: list[dict[str, Any]]) -> str:
    """Hiển thị văn bản tiếng Việt với các thực thể du lịch được tô màu an toàn."""
    if not entities:
        return f'<div class="entity-box">{html.escape(text)}</div>'

    pieces: list[str] = []
    cursor = 0
    for ent in sorted(entities, key=lambda e: e["start"]):
        start, end = int(ent["start"]), int(ent["end"])
        if start < cursor or end > len(text):
            continue
        pieces.append(html.escape(text[cursor:start]))
        span_txt = html.escape(text[start:end])
        label = html.escape(ent["entity_group"])
        color = ent.get("color", "#0EA5E9")
        badge = (
            f'<mark style="background:{color}22; border:1px solid {color}; '
            f'border-radius:6px; padding:2px 6px; margin:0 2px; color:#0F172A;">'
            f"{span_txt} "
            f'<span style="background:{color}; color:#FFFFFF; border-radius:4px; '
            f'padding:1px 5px; font-size:0.72rem; font-weight:700; vertical-align:middle;">'
            f"{label}</span></mark>"
        )
        pieces.append(badge)
        cursor = end

    pieces.append(html.escape(text[cursor:]))
    return f'<div class="entity-box">{"".join(pieces)}</div>'


def build_aspect_chart(aspects_df: pd.DataFrame) -> go.Figure:
    """Vẽ biểu đồ cột phân kỳ cảm xúc theo từng khía cạnh [-1.0, +1.0]."""
    color_map = {"POSITIVE": "#10B981", "NEGATIVE": "#EF4444", "MIXED": "#F59E0B"}
    df_plot = aspects_df.sort_values("signed_score", ascending=True)
    colors = [color_map.get(s, "#64748B") for s in df_plot["sentiment"]]

    fig = go.Figure(
        go.Bar(
            x=df_plot["signed_score"],
            y=[f"{row['icon']} {row['aspect_label']}" for _, row in df_plot.iterrows()],
            orientation="h",
            marker_color=colors,
            text=[f"{row['sentiment']} ({row['signed_score']:+.2f})" for _, row in df_plot.iterrows()],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Điểm Cảm xúc theo Khía cạnh (-1.0 Tiêu cực đến +1.0 Tích cực)",
        xaxis=dict(range=[-1.1, 1.1], zeroline=True, zerolinewidth=2, zerolinecolor="#94A3B8"),
        yaxis_title=None,
        xaxis_title="Điểm cực tính",
        height=max(280, 52 * len(df_plot)),
        margin=dict(l=10, r=20, t=45, b=30),
    )
    return fig


def build_topic_chart(topics_df: pd.DataFrame, threshold: float) -> go.Figure:
    """Vẽ biểu đồ điểm liên quan của 9 chủ đề du lịch (Zero-Shot NLI)."""
    df_plot = topics_df.sort_values("score", ascending=True)
    colors = ["#2563EB" if det else "#CBD5E1" for det in df_plot["detected"]]

    fig = go.Figure(
        go.Bar(
            x=df_plot["score"],
            y=[f"{row['icon']} {row['topic_label']}" for _, row in df_plot.iterrows()],
            orientation="h",
            marker_color=colors,
            text=[f"{sc:.2f}" for sc in df_plot["score"]],
            textposition="outside",
        )
    )
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text=f"Ngưỡng ({threshold:.2f})",
    )
    fig.update_layout(
        title="Phát hiện Chủ đề Đánh giá Du lịch (Zero-Shot NLI)",
        xaxis=dict(range=[0, 1.08], title="Mức độ liên quan"),
        yaxis_title=None,
        height=360,
        margin=dict(l=10, r=30, t=45, b=30),
    )
    return fig


def build_intent_chart(intents_df: pd.DataFrame) -> go.Figure:
    """Vẽ biểu đồ phân phối xác suất 8 ý định yêu cầu của khách du lịch."""
    df_plot = intents_df.sort_values("confidence", ascending=True)
    fig = px.bar(
        df_plot,
        x="confidence",
        y=df_plot.apply(lambda r: f"{r['icon']} {r['intent_label']}", axis=1),
        orientation="h",
        color="confidence",
        color_continuous_scale="Tealgrn",
        text=df_plot["confidence"].map(lambda v: f"{v * 100:.1f}%"),
    )
    fig.update_layout(
        title="Phân phối Xác suất Ý định (mDeBERTa-v3 Zero-Shot)",
        xaxis=dict(range=[0, 1.05], title="Độ tin cậy chuẩn hóa"),
        yaxis_title=None,
        coloraxis_showscale=False,
        height=340,
        margin=dict(l=10, r=30, t=45, b=30),
    )
    return fig


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="hero-card">
            <h1>🧭 MyTravelHelper — Trợ lý Du lịch AI Tiếng Việt</h1>
            <p>
                Sử dụng duy nhất 1 mô hình Hugging Face cục bộ trên CPU (<code>{PRIMARY_MODEL_ID}</code>, ~532 MB):
                Phân tích Cảm xúc &amp; Khía cạnh (ABSA) • Phát hiện Chủ đề • Phân loại Ý định &amp; Trích xuất Thực thể
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "history" not in st.session_state:
        st.session_state["history"] = []

    manager = get_cached_model_manager()
    review_analyzer = TravelReviewAnalyzer(manager)
    request_analyzer = TravelRequestAnalyzer(manager)

    with st.sidebar:
        st.header("⚙️ Cấu hình Mô hình")
        status = manager.runtime_status()
        st.success(f"Thiết bị: **{status['device']}** (`torch {status['torch_version']}`)")
        st.caption(f"Mô hình: `{status['model_id']}`")

        aspect_threshold = st.slider(
            "Ngưỡng Khía cạnh (ABSA)",
            min_value=0.15,
            max_value=0.65,
            value=0.28,
            step=0.02,
        )
        topic_threshold = st.slider(
            "Ngưỡng Chủ đề (Topics)",
            min_value=0.10,
            max_value=0.60,
            value=0.22,
            step=0.02,
        )
        secondary_intent_threshold = st.slider(
            "Ngưỡng Ý định phụ",
            min_value=0.10,
            max_value=0.45,
            value=0.20,
            step=0.02,
        )

        st.divider()
        st.subheader("📜 Lịch sử phiên làm việc")
        st.metric("Số lượt phân tích", len(st.session_state["history"]))
        if st.session_state["history"]:
            st.download_button(
                "⬇️ Xuất nhật ký (JSON)",
                data=json.dumps(st.session_state["history"], indent=2, ensure_ascii=False),
                file_name="mytravelhelper_nhat_ky.json",
                mime="application/json",
                width="stretch",
            )
            if st.button("🗑️ Xóa lịch sử", width="stretch"):
                st.session_state["history"] = []
                st.rerun()

    tab_review, tab_request, tab_batch, tab_models = st.tabs(
        [
            "⭐ Đánh giá, Khía cạnh & Chủ đề",
            "🧳 Ý định & Thực thể Du lịch",
            "📊 Phân tích Hàng loạt",
            "🤗 Mô hình & Bộ nhớ đệm",
        ]
    )

    # --- TAB 1: PHÂN TÍCH ĐÁNH GIÁ, KHÍA CẠNH (ABSA) & CHỦ ĐỀ ---
    with tab_review:
        st.subheader("Phân tích Đánh giá Du lịch Tiếng Việt (Cảm xúc + ABSA + Chủ đề)")
        custom_lbl = "(Tự nhập văn bản)"
        preset_options = [custom_lbl] + list(SAMPLE_REVIEWS.keys())
        chosen_preset = st.selectbox(
            "Chọn bài đánh giá mẫu hoặc tự nhập:",
            options=preset_options,
            index=1,
        )
        default_review = SAMPLE_REVIEWS[chosen_preset] if chosen_preset != custom_lbl else ""
        review_input = st.text_area(
            "Nhập nội dung đánh giá khách sạn, resort, chuyến bay hoặc nhà hàng:",
            value=default_review,
            height=130,
            placeholder="Ví dụ: Phòng hướng biển rất sạch sẽ và nhân viên thân thiện, tuy nhiên buffet sáng hơi đắt...",
        )

        if st.button("🔍 Phân tích Đánh giá", type="primary"):
            try:
                with st.spinner("Đang phân tích bằng mDeBERTa-v3 trên CPU..."):
                    res = review_analyzer.analyze_review(
                        review_input,
                        aspect_threshold=aspect_threshold,
                        topic_threshold=topic_threshold,
                    )
                st.session_state["last_review_result"] = res
                st.session_state["history"].append(
                    {
                        "loai": "danh_gia",
                        "van_ban": res["text"],
                        "tong_quan": res["overall"],
                        "khia_canh": res["aspects"],
                        "chu_de": [t["topic_label"] for t in res["detected_topics"]],
                    }
                )
            except ValidationError as exc:
                st.error(str(exc))

        if "last_review_result" in st.session_state:
            res = st.session_state["last_review_result"]
            ov = res["overall"]
            label_vi = {
                "POSITIVE": "🟢 TÍCH CỰC",
                "NEGATIVE": "🔴 TIÊU CỰC",
                "MIXED": "🟡 HỖN HỢP",
                "NEUTRAL": "⚪ TRUNG LẬP",
            }.get(ov["label"], ov["label"])

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Cảm xúc tổng thể", label_vi)
            c2.metric("Điểm cực tính", f"{ov['net_sentiment_score']:+.2f}")
            c3.metric("Ước tính sao", f"★ {ov['estimated_stars']:.1f} / 5.0")
            c4.metric(
                "Phân bố mệnh đề",
                f"{ov['positive_clauses']}+ / {ov['negative_clauses']}- ({res['latency_ms']} ms)",
            )

            col_left, col_right = st.columns([1.15, 1.0])
            with col_left:
                st.markdown("#### 🎯 Phân tích Cảm xúc theo Khía cạnh (ABSA)")
                if not res["aspects_df"].empty:
                    st.plotly_chart(build_aspect_chart(res["aspects_df"]), width="stretch")
                    st.dataframe(
                        res["aspects_df"][
                            ["icon", "aspect_label", "sentiment", "signed_score", "relevance", "evidence"]
                        ],
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.info("Chưa có khía cạnh nào vượt ngưỡng hiện tại.")

            with col_right:
                st.markdown("#### 🏷️ Chủ đề được nhắc đến")
                if res["detected_topics"]:
                    pills_html = "".join(
                        f'<span class="topic-pill">{t["icon"]} {html.escape(t["topic_label"])} '
                        f'({t["score"]:.2f})</span>'
                        for t in res["detected_topics"]
                    )
                    st.markdown(pills_html, unsafe_allow_html=True)
                else:
                    st.caption("Không có chủ đề nào vượt ngưỡng.")

                st.plotly_chart(build_topic_chart(res["topics_df"], topic_threshold), width="stretch")

            with st.expander("🔎 Xem chi tiết tách mệnh đề (Clause Segmentation)"):
                st.dataframe(pd.DataFrame(res["clauses"]), width="stretch", hide_index=True)

    # --- TAB 2: PHÂN LOẠI Ý ĐỊNH & TRÍCH XUẤT THỰC THỂ ---
    with tab_request:
        st.subheader("Hiểu Yêu cầu Du khách (Phân loại Ý định + Trích xuất Thực thể)")
        custom_req_lbl = "(Tự nhập yêu cầu)"
        req_presets = [custom_req_lbl] + list(SAMPLE_USER_REQUESTS.keys())
        chosen_req_preset = st.selectbox(
            "Chọn yêu cầu du lịch mẫu hoặc tự nhập:",
            options=req_presets,
            index=1,
        )
        default_req = SAMPLE_USER_REQUESTS[chosen_req_preset] if chosen_req_preset != custom_req_lbl else ""
        req_input = st.text_area(
            "Nhập câu hỏi hoặc yêu cầu hỗ trợ du lịch bằng tiếng Việt:",
            value=default_req,
            height=110,
            placeholder="Ví dụ: Tìm giúp mình vé máy bay khứ hồi từ TP. Hồ Chí Minh đi Đà Nẵng ngày 15/5...",
        )

        if st.button("🧭 Phân tích Yêu cầu", type="primary"):
            try:
                with st.spinner("Đang phân loại ý định và trích xuất thực thể..."):
                    q_res = request_analyzer.analyze_request(
                        req_input,
                        secondary_intent_threshold=secondary_intent_threshold,
                    )
                st.session_state["last_request_result"] = q_res
                st.session_state["history"].append(
                    {
                        "loai": "yeu_cau",
                        "van_ban": q_res["text"],
                        "y_dinh_chinh": q_res["primary_intent"]["intent_label"],
                        "thuc_the": [(e["text"], e["entity_group"]) for e in q_res["entities"]],
                    }
                )
            except ValidationError as exc:
                st.error(str(exc))

        if "last_request_result" in st.session_state:
            q_res = st.session_state["last_request_result"]
            prim = q_res["primary_intent"]
            secs = q_res["secondary_intents"]

            m1, m2, m3 = st.columns(3)
            m1.metric("Ý định chính", f"{prim['icon']} {prim['intent_label']}")
            m2.metric("Độ tin cậy", f"{prim['confidence'] * 100:.1f}%")
            m3.metric("Thực thể trích xuất", f"{len(q_res['entities'])} ({q_res['latency_ms']} ms)")

            if secs:
                st.caption(
                    "Ý định phụ phát hiện: "
                    + ", ".join(f"**{s['icon']} {s['intent_label']}** ({s['confidence']*100:.1f}%)" for s in secs)
                )

            st.markdown(
                f'<div class="assistant-brief"><strong>🤖 Đề xuất Hành động của Trợ lý AI:</strong><br>'
                f'{html.escape(q_res["assistant_brief"])}</div>',
                unsafe_allow_html=True,
            )

            st.markdown("#### ✨ Đánh dấu Thực thể & Tham số Du lịch")
            st.markdown(
                render_highlighted_entities_html(q_res["text"], q_res["entities"]),
                unsafe_allow_html=True,
            )

            st.write("")
            left_q, right_q = st.columns([1.05, 1.0])
            with left_q:
                st.plotly_chart(build_intent_chart(q_res["intents_df"]), width="stretch")
            with right_q:
                st.markdown("#### 📋 Bảng Thực thể Trích xuất")
                if not q_res["entities_df"].empty:
                    st.dataframe(
                        q_res["entities_df"][
                            ["text", "entity_group", "category", "confidence", "source"]
                        ],
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.info("Không phát hiện thực thể du lịch nào trong câu yêu cầu.")

    # --- TAB 3: PHÂN TÍCH HÀNG LOẠT ---
    with tab_batch:
        st.subheader("Phân tích Hàng loạt Đánh giá Du lịch (Tính năng mở rộng)")
        st.caption(
            "Dán nhiều bài đánh giá (mỗi dòng 1 đánh giá) hoặc tải lên tệp CSV có cột `review` / `danh_gia` "
            "để tổng hợp mức độ hài lòng theo khía cạnh và tỷ lệ chủ đề."
        )
        uploaded_csv = st.file_uploader("Tùy chọn: Tải lên tệp CSV", type=["csv"])
        batch_text = st.text_area(
            "Danh sách bài đánh giá (mỗi dòng 1 bài):",
            value="\n".join(SAMPLE_REVIEWS.values()),
            height=170,
        )

        if st.button("📊 Chạy Phân tích Hàng loạt", type="primary"):
            reviews_list: list[str] = []
            if uploaded_csv is not None:
                df_up = pd.read_csv(uploaded_csv)
                col_candidates = [c for c in df_up.columns if c.lower() in ("review", "text", "comment", "danh_gia")]
                if not col_candidates:
                    st.error("Tệp CSV cần có cột `review`, `text`, `comment` hoặc `danh_gia`.")
                else:
                    reviews_list = df_up[col_candidates[0]].dropna().astype(str).tolist()[:25]
            else:
                reviews_list = [ln.strip() for ln in batch_text.splitlines() if ln.strip()]

            if reviews_list:
                with st.spinner("Đang phân tích hàng loạt bài đánh giá..."):
                    batch_out = review_analyzer.analyze_batch(
                        reviews_list,
                        aspect_threshold=aspect_threshold,
                        topic_threshold=topic_threshold,
                    )
                st.session_state["last_batch_result"] = batch_out

        if "last_batch_result" in st.session_state:
            b_res = st.session_state["last_batch_result"]
            b1, b2 = st.columns(2)
            b1.metric("Tổng số bài đánh giá", b_res["review_count"])
            b2.metric("Điểm sao trung bình", f"★ {b_res['avg_stars']:.2f} / 5.0")

            st.dataframe(b_res["reviews_df"], width="stretch", hide_index=True)

            bc1, bc2 = st.columns(2)
            with bc1:
                st.markdown("#### Tổng hợp Cảm xúc theo Khía cạnh")
                if not b_res["aspect_summary_df"].empty:
                    st.dataframe(b_res["aspect_summary_df"], width="stretch", hide_index=True)
            with bc2:
                st.markdown("#### Tỷ lệ Chủ đề xuất hiện")
                if not b_res["topic_summary_df"].empty:
                    st.dataframe(b_res["topic_summary_df"], width="stretch", hide_index=True)

            st.download_button(
                "⬇️ Tải xuống báo cáo CSV",
                data=b_res["reviews_df"].to_csv(index=False).encode("utf-8-sig"),
                file_name="mytravelhelper_bao_cao.csv",
                mime="text/csv",
            )

    # --- TAB 4: MÔ HÌNH & BỘ NHỚ ĐỆM HUGGING FACE ---
    with tab_models:
        st.subheader("Mô hình Hugging Face Cục bộ đang sử dụng")
        st.dataframe(get_model_catalog_table(), width="stretch", hide_index=True)

        st.subheader("Trạng thái Bộ nhớ đệm Cục bộ (`~/.cache/huggingface/hub`)")
        st.caption(
            "Trọng số mô hình được lưu trong thư mục cache toàn cục của hệ thống, "
            "không bao giờ lưu bên trong thư mục mã nguồn bài nộp."
        )
        st.dataframe(inspect_local_cache(), width="stretch", hide_index=True)

        st.divider()
        st.subheader("🔎 Tìm kiếm Mô hình trên Hugging Face Hub (`huggingface_hub.HfApi`)")
        hc1, hc2, hc3 = st.columns([1.2, 1.2, 0.8])
        hub_tag = hc1.selectbox(
            "Tác vụ (pipeline_tag):",
            options=["zero-shot-classification", "text-classification", "token-classification"],
        )
        hub_query = hc2.text_input("Từ khóa tìm kiếm:", value="mDeBERTa-v3-base-xnli")
        hub_limit = hc3.number_input("Số kết quả:", min_value=3, max_value=15, value=5)

        if st.button("🌐 Tìm trên Hugging Face Hub"):
            try:
                df_hub = search_hub_models(
                    hub_tag,
                    search_query=hub_query.strip() or None,
                    limit=int(hub_limit),
                )
                st.dataframe(df_hub, width="stretch", hide_index=True)
            except Exception as exc:
                st.warning(f"Không thể kết nối Hugging Face Hub API: {exc}")


if __name__ == "__main__":
    main()
