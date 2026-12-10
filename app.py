"""MyTravelHelper — Trợ lý Du lịch AI Đa ngôn ngữ (mDeBERTa-v3 + Google Translate / Fallback Opus-MT)."""

from __future__ import annotations

import html
import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    PRIMARY_MODEL_ID,
    SAMPLE_MULTILINGUAL_REQUESTS,
    SAMPLE_MULTILINGUAL_REVIEWS,
    SAMPLE_TRANSLATION_PASSAGES,
)
from src.hub_explorer import (
    get_model_catalog_table,
    get_translation_models_table,
    inspect_local_cache,
    search_hub_models,
)
from src.model_manager import ModelManager
from src.request_analyzer import TravelRequestAnalyzer
from src.review_analyzer import TravelReviewAnalyzer
from src.translator import (
    MAX_GOOGLETRANS_CHARS,
    TranslationError,
    TranslationService,
    format_language_name,
    get_cloud_translation_config_status,
    get_googletrans_package_version,
    get_translation_service,
    swap_direction,
)
from src.validators import ValidationError

st.set_page_config(
    page_title="MyTravelHelper — Trợ lý Du lịch AI Đa ngôn ngữ",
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
    .lang-pill {
        display: inline-block;
        background: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
        border-radius: 999px;
        padding: 0.22rem 0.72rem;
        margin-right: 0.4rem;
        font-size: 0.84rem;
        font-weight: 600;
    }
    .translation-box {
        background: #F8FAFC;
        border-left: 4px solid #2563EB;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.85rem 1.05rem;
        margin: 0.65rem 0 1rem 0;
        color: #1E293B;
        font-size: 0.94rem;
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

PROVIDER_OPTIONS: dict[str, tuple[str, bool]] = {
    "Google Translate miễn phí (googletrans 4.x + Fallback Opus-MT)": ("googletrans", True),
    "Google Translate miễn phí (chỉ googletrans 4.x)": ("googletrans", False),
    "Mô hình dịch cục bộ (Helsinki-NLP Opus-MT)": ("local_opus_mt", False),
    "Google Cloud Translation API (.env + Fallback Opus-MT)": ("google_cloud", True),
}


@st.cache_resource(show_spinner="Đang tải mô hình mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 trên CPU...")
def get_cached_model_manager() -> ModelManager:
    """Nạp duy nhất 1 lần mô hình mDeBERTa-v3 (~532 MB) nhờ @st.cache_resource."""
    manager = ModelManager(device=-1)
    manager.preload_all()
    return manager


@st.cache_resource
def get_cached_translator(provider: str, enable_fallback: bool) -> TranslationService:
    """Tạo và lưu bộ nhớ đệm dịch vụ dịch máy theo cấu hình người dùng."""
    return get_translation_service(provider, enable_fallback=enable_fallback)


def render_highlighted_entities_html(text: str, entities: list[dict[str, Any]]) -> str:
    """Hiển thị văn bản với các thực thể du lịch được tô màu an toàn."""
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


def render_translation_banner(res: dict[str, Any]) -> None:
    """Hiển thị nhãn ngôn ngữ phát hiện và bản dịch song ngữ Anh <-> Việt."""
    lang = res.get("language", "vi")
    lang_label = format_language_name(lang)
    meta = res.get("translation_meta") or {}
    provider = meta.get("provider", "direct")
    fb_badge = " (Fallback cục bộ)" if meta.get("used_fallback") else ""

    pills = f'<span class="lang-pill">🌐 Ngôn ngữ đầu vào: {html.escape(lang_label)}</span>'
    if res.get("was_translated_for_analysis"):
        pills += (
            f'<span class="lang-pill">🔄 Đã dịch sang Tiếng Việt qua '
            f'{html.escape(str(provider))}{fb_badge}</span>'
        )
    elif res.get("bilingual_translation"):
        pills += (
            f'<span class="lang-pill">🔄 Bản dịch Tiếng Anh tham khảo qua '
            f'{html.escape(str(provider))}{fb_badge}</span>'
        )
    st.markdown(pills, unsafe_allow_html=True)

    bilingual = res.get("bilingual_translation")
    if bilingual:
        title = (
            "Bản dịch sang Tiếng Việt (dùng cho pipeline phân tích NLP):"
            if res.get("was_translated_for_analysis")
            else "Bản dịch song ngữ sang Tiếng Anh (hỗ trợ nhân viên/đối tác quốc tế):"
        )
        st.markdown(
            f'<div class="translation-box"><strong>🌐 {title}</strong><br>'
            f"{html.escape(bilingual)}</div>",
            unsafe_allow_html=True,
        )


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
            <h1>🧭 MyTravelHelper — Trợ lý Du lịch AI Đa ngôn ngữ (Anh ↔ Việt)</h1>
            <p>
                Nâng cấp tuần 09 với module dịch tách biệt (<code>src/translator.py</code>: Google Translate
                <code>googletrans</code> 4.x + fallback <code>Helsinki-NLP/opus-mt</code>) kết hợp
                <code>{PRIMARY_MODEL_ID}</code> trên CPU: Cảm xúc &amp; ABSA • Phát hiện Chủ đề •
                Ý định &amp; Thực thể • Dịch đoạn văn Anh ↔ Việt
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "tr_src" not in st.session_state:
        st.session_state["tr_src"] = "vi"
    if "tr_dest" not in st.session_state:
        st.session_state["tr_dest"] = "en"
    if "tr_input_text" not in st.session_state:
        first_passage = next(iter(SAMPLE_TRANSLATION_PASSAGES.values()))
        st.session_state["tr_input_text"] = first_passage["text"]

    manager = get_cached_model_manager()

    with st.sidebar:
        st.header("⚙️ Cấu hình Mô hình & Dịch máy")
        status = manager.runtime_status()
        st.success(f"Thiết bị: **{status['device']}** (`torch {status['torch_version']}`)")
        st.caption(f"NLP: `{status['model_id']}`")
        st.caption(f"Google Translate: `googletrans {get_googletrans_package_version()}`")

        selected_provider_label = st.selectbox(
            "Dịch vụ Dịch máy (`src/translator.py`):",
            options=list(PROVIDER_OPTIONS.keys()),
            index=0,
        )
        provider_key, enable_fallback = PROVIDER_OPTIONS[selected_provider_label]
        auto_translate = st.checkbox("Tự động nhận diện & dịch đa ngôn ngữ", value=True)
        include_bilingual = st.checkbox("Hiển thị bản dịch song ngữ Anh ↔ Việt", value=True)

        st.divider()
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
        st.metric("Số lượt xử lý", len(st.session_state["history"]))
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

    translator_service = get_cached_translator(provider_key, enable_fallback)
    review_analyzer = TravelReviewAnalyzer(manager, translator_service)
    request_analyzer = TravelRequestAnalyzer(manager, translator_service)

    tab_review, tab_request, tab_translate, tab_batch, tab_models = st.tabs(
        [
            "⭐ Đánh giá, Khía cạnh & Chủ đề",
            "🧳 Ý định & Thực thể Du lịch",
            "🌐 Dịch Văn bản Anh ↔ Việt",
            "📊 Phân tích Hàng loạt",
            "🤗 Mô hình & Dịch vụ Dịch",
        ]
    )

    # --- TAB 1: PHÂN TÍCH ĐÁNH GIÁ, KHÍA CẠNH (ABSA) & CHỦ ĐỀ (ĐA NGÔN NGỮ) ---
    with tab_review:
        st.subheader("Phân tích Đánh giá Du lịch Đa ngôn ngữ (Cảm xúc + ABSA + Chủ đề)")
        st.caption(
            "Hỗ trợ nhập trực tiếp **Tiếng Việt**, **Tiếng Anh** hoặc các ngôn ngữ khác — "
            "hệ thống tự động phát hiện ngôn ngữ và dịch qua module tách biệt `src/translator.py`."
        )
        custom_lbl = "(Tự nhập văn bản)"
        preset_options = [custom_lbl] + list(SAMPLE_MULTILINGUAL_REVIEWS.keys())
        chosen_preset = st.selectbox(
            "Chọn bài đánh giá mẫu (Tiếng Việt / Tiếng Anh) hoặc tự nhập:",
            options=preset_options,
            index=1,
        )
        default_review = SAMPLE_MULTILINGUAL_REVIEWS[chosen_preset] if chosen_preset != custom_lbl else ""
        review_input = st.text_area(
            "Nhập nội dung đánh giá khách sạn, resort, chuyến bay hoặc nhà hàng:",
            value=default_review,
            height=130,
            placeholder="Ví dụ: Phòng hướng biển rất sạch sẽ... hoặc The ocean-view room was spotless...",
        )

        if st.button("🔍 Phân tích Đánh giá", type="primary"):
            try:
                with st.spinner("Đang nhận diện ngôn ngữ, dịch máy và phân tích bằng mDeBERTa-v3..."):
                    res = review_analyzer.analyze_review(
                        review_input,
                        aspect_threshold=aspect_threshold,
                        topic_threshold=topic_threshold,
                        auto_translate=auto_translate,
                        include_bilingual_translation=include_bilingual,
                    )
                st.session_state["last_review_result"] = res
                st.session_state["history"].append(
                    {
                        "loai": "danh_gia",
                        "ngon_ngu": res["language"],
                        "van_ban": res["text"],
                        "ban_dich": res.get("bilingual_translation"),
                        "tong_quan": res["overall"],
                        "khia_canh": res["aspects"],
                        "chu_de": [t["topic_label"] for t in res["detected_topics"]],
                    }
                )
            except (ValidationError, TranslationError) as exc:
                st.error(str(exc))

        if "last_review_result" in st.session_state:
            res = st.session_state["last_review_result"]
            render_translation_banner(res)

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

    # --- TAB 2: PHÂN LOẠI Ý ĐỊNH & TRÍCH XUẤT THỰC THỂ (ĐA NGÔN NGỮ) ---
    with tab_request:
        st.subheader("Hiểu Yêu cầu Du khách Đa ngôn ngữ (Ý định + Thực thể)")
        st.caption(
            "Hỗ trợ yêu cầu bằng **Tiếng Việt** hoặc **Tiếng Anh / đa ngôn ngữ**. "
            "Khi đầu vào là Tiếng Anh, hệ thống tự động dịch để trích xuất thực thể và phản hồi song ngữ."
        )
        custom_req_lbl = "(Tự nhập yêu cầu)"
        req_presets = [custom_req_lbl] + list(SAMPLE_MULTILINGUAL_REQUESTS.keys())
        chosen_req_preset = st.selectbox(
            "Chọn yêu cầu du lịch mẫu (Tiếng Việt / Tiếng Anh) hoặc tự nhập:",
            options=req_presets,
            index=1,
        )
        default_req = SAMPLE_MULTILINGUAL_REQUESTS[chosen_req_preset] if chosen_req_preset != custom_req_lbl else ""
        req_input = st.text_area(
            "Nhập câu hỏi hoặc yêu cầu hỗ trợ du lịch:",
            value=default_req,
            height=110,
            placeholder="Ví dụ: Tìm vé máy bay đi Đà Nẵng... hoặc Book a flight to Da Nang...",
        )

        if st.button("🧭 Phân tích Yêu cầu", type="primary"):
            try:
                with st.spinner("Đang nhận diện ngôn ngữ, phân loại ý định và trích xuất thực thể..."):
                    q_res = request_analyzer.analyze_request(
                        req_input,
                        secondary_intent_threshold=secondary_intent_threshold,
                        auto_translate=auto_translate,
                        include_bilingual_translation=include_bilingual,
                    )
                st.session_state["last_request_result"] = q_res
                st.session_state["history"].append(
                    {
                        "loai": "yeu_cau",
                        "ngon_ngu": q_res["language"],
                        "van_ban": q_res["text"],
                        "y_dinh_chinh": q_res["primary_intent"]["intent_label"],
                        "thuc_the": [(e["text"], e["entity_group"]) for e in q_res["entities"]],
                    }
                )
            except (ValidationError, TranslationError) as exc:
                st.error(str(exc))

        if "last_request_result" in st.session_state:
            q_res = st.session_state["last_request_result"]
            render_translation_banner(q_res)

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
                f'<div class="assistant-brief"><strong>🤖 Đề xuất Hành động của Trợ lý AI (Tiếng Việt):</strong><br>'
                f'{html.escape(q_res["assistant_brief"])}</div>',
                unsafe_allow_html=True,
            )
            if q_res.get("localized_assistant_brief"):
                orig_lang_name = format_language_name(q_res["language"])
                st.markdown(
                    f'<div class="translation-box"><strong>💬 Phản hồi dịch sang {html.escape(orig_lang_name)}:</strong><br>'
                    f'{html.escape(q_res["localized_assistant_brief"])}</div>',
                    unsafe_allow_html=True,
                )

            st.markdown("#### ✨ Đánh dấu Thực thể & Tham số Du lịch")
            st.markdown(
                render_highlighted_entities_html(q_res["analysis_text"], q_res["entities"]),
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

    # --- TAB 3: DỊCH ĐOẠN VĂN BẢN ANH <-> VIỆT CÓ ĐẢO CHIỀU (ADVANCED TASK 4) ---
    with tab_translate:
        st.subheader("🌐 Dịch Đoạn Văn Du lịch Anh ↔ Việt (Hỗ trợ Đảo chiều)")
        st.caption(
            "Dịch đoạn văn du lịch (đánh giá, lịch trình, quy định khách sạn, thông báo thị thực...) "
            "giữa Tiếng Anh và Tiếng Việt với nút **Đảo chiều nhanh** và cơ chế tự động chia đoạn / fallback cục bộ."
        )

        def _load_sample_passage() -> None:
            chosen_key = st.session_state.get("tr_passage_choice")
            if chosen_key in SAMPLE_TRANSLATION_PASSAGES:
                chosen_p = SAMPLE_TRANSLATION_PASSAGES[chosen_key]
                st.session_state["tr_src"] = chosen_p["src"]
                st.session_state["tr_dest"] = chosen_p["dest"]
                st.session_state["tr_input_text"] = chosen_p["text"]
                st.session_state.pop("last_translation_result", None)

        def _swap_translation_direction() -> None:
            new_src, new_dest = swap_direction(
                st.session_state.get("tr_src", "vi"),
                st.session_state.get("tr_dest", "en"),
            )
            st.session_state["tr_src"] = new_src
            st.session_state["tr_dest"] = new_dest
            last_tr_obj = st.session_state.get("last_translation_result")
            if last_tr_obj and getattr(last_tr_obj, "translated_text", ""):
                st.session_state["tr_input_text"] = last_tr_obj.translated_text
                st.session_state.pop("last_translation_result", None)

        # Chọn đoạn văn mẫu
        preset_col, load_col = st.columns([3.0, 1.0])
        preset_col.selectbox(
            "Chọn đoạn văn du lịch mẫu:",
            options=list(SAMPLE_TRANSLATION_PASSAGES.keys()),
            key="tr_passage_choice",
        )
        load_col.write("")
        load_col.write("")
        load_col.button("📥 Nạp mẫu", width="stretch", on_click=_load_sample_passage)

        # Thanh chọn chiều dịch + nút Đảo chiều (Swap Direction)
        dir_c1, dir_swap, dir_c2 = st.columns([2.2, 1.0, 2.2])
        src_options = ["vi", "en", "auto"]
        dest_options = ["en", "vi"]

        with dir_c1:
            st.selectbox(
                "Ngôn ngữ nguồn:",
                options=src_options,
                format_func=format_language_name,
                key="tr_src",
            )

        with dir_c2:
            st.selectbox(
                "Ngôn ngữ đích:",
                options=dest_options,
                format_func=format_language_name,
                key="tr_dest",
            )

        with dir_swap:
            st.write("")
            st.write("")
            st.button(
                "⇄ Đảo chiều",
                width="stretch",
                help="Đảo chiều dịch Anh ↔ Việt",
                on_click=_swap_translation_direction,
            )

        # Đảm bảo không trùng nguồn-đích khi người dùng chọn thủ công
        if st.session_state["tr_src"] != "auto" and st.session_state["tr_src"] == st.session_state["tr_dest"]:
            st.warning("Ngôn ngữ nguồn và đích đang trùng nhau — hãy bấm **⇄ Đảo chiều** hoặc chọn ngôn ngữ đích khác.")

        in_col, out_col = st.columns(2)
        with in_col:
            source_passage = st.text_area(
                f"Văn bản nguồn ({format_language_name(st.session_state['tr_src'])}):",
                height=210,
                key="tr_input_text",
                placeholder="Nhập đoạn văn Tiếng Việt hoặc Tiếng Anh cần dịch...",
            )
            char_count = len(source_passage)
            st.caption(
                f"Độ dài: **{char_count:,} / {MAX_GOOGLETRANS_CHARS:,}** ký tự "
                f"(văn bản dài sẽ tự động được chia đoạn an toàn)."
            )

            translate_clicked = st.button("🌐 Dịch văn bản", type="primary", width="stretch")

        if translate_clicked:
            if not source_passage.strip():
                st.error("Vui lòng nhập đoạn văn cần dịch.")
            else:
                try:
                    with st.spinner("Đang dịch qua module src/translator.py..."):
                        tr_result = translator_service.translate(
                            source_passage,
                            src=st.session_state["tr_src"],
                            dest=st.session_state["tr_dest"],
                        )
                    st.session_state["last_translation_result"] = tr_result
                    st.session_state["history"].append(
                        {
                            "loai": "dich_van_ban",
                            "chieu": f"{tr_result.detected_lang} -> {tr_result.dest_lang}",
                            "nha_cung_cap": tr_result.provider,
                            "dung_fallback": tr_result.used_fallback,
                            "ban_goc": tr_result.original_text[:120],
                            "ban_dich": tr_result.translated_text[:120],
                        }
                    )
                except (TranslationError, ValueError) as exc:
                    st.error(f"Lỗi dịch văn bản: {exc}")

        with out_col:
            last_tr = st.session_state.get("last_translation_result")
            output_value = last_tr.translated_text if last_tr else ""
            st.text_area(
                f"Kết quả dịch ({format_language_name(st.session_state['tr_dest'])}):",
                value=output_value,
                height=210,
                disabled=False,
                key="tr_output_area",
            )
            if last_tr:
                tm1, tm2, tm3 = st.columns(3)
                tm1.metric("Chiều dịch", f"{last_tr.detected_lang.upper()} → {last_tr.dest_lang.upper()}")
                tm2.metric("Dịch vụ", last_tr.provider)
                tm3.metric("Thời gian", f"{last_tr.latency_ms} ms")

                if last_tr.actually_translated:
                    st.success(
                        f"✅ Đã xác nhận văn bản đã được dịch thực sự ({last_tr.chunks} đoạn)."
                        + (f" Đã tự động dùng fallback do: {last_tr.fallback_reason}" if last_tr.used_fallback else "")
                    )
                else:
                    st.info("ℹ️ Văn bản đầu vào trùng ngôn ngữ đích hoặc không có từ ngữ cần dịch.")

                st.download_button(
                    "⬇️ Tải bản dịch (.txt)",
                    data=last_tr.translated_text.encode("utf-8"),
                    file_name=f"mytravelhelper_translation_{last_tr.detected_lang}_to_{last_tr.dest_lang}.txt",
                    mime="text/plain",
                    width="stretch",
                )

    # --- TAB 4: PHÂN TÍCH HÀNG LOẠT ĐA NGÔN NGỮ ---
    with tab_batch:
        st.subheader("Phân tích Hàng loạt Đánh giá Du lịch Đa ngôn ngữ (Tính năng mở rộng)")
        st.caption(
            "Hỗ trợ trộn lẫn đánh giá **Tiếng Việt** và **Tiếng Anh** trong cùng danh sách hoặc tệp CSV "
            "(cột `review`, `text`, `comment` hoặc `danh_gia`)."
        )
        uploaded_csv = st.file_uploader("Tùy chọn: Tải lên tệp CSV", type=["csv"])
        default_batch_lines = [
            SAMPLE_MULTILINGUAL_REVIEWS["Resort Đà Nẵng (Phòng/Nhân viên tốt, Giá buffet & Wi-Fi tệ)"],
            SAMPLE_MULTILINGUAL_REVIEWS["Homestay Hội An tuyệt vời (Tích cực)"],
            SAMPLE_MULTILINGUAL_REVIEWS["[English] Da Nang Beach Resort (Mixed Review)"],
            SAMPLE_MULTILINGUAL_REVIEWS["[English] Delayed Flight Experience (Negative)"],
        ]
        batch_text = st.text_area(
            "Danh sách bài đánh giá (mỗi dòng 1 bài, hỗ trợ Tiếng Việt & Tiếng Anh):",
            value="\n".join(default_batch_lines),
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
                with st.spinner("Đang nhận diện ngôn ngữ và phân tích hàng loạt bài đánh giá..."):
                    batch_out = review_analyzer.analyze_batch(
                        reviews_list,
                        aspect_threshold=aspect_threshold,
                        topic_threshold=topic_threshold,
                        auto_translate=auto_translate,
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

    # --- TAB 5: MÔ HÌNH, DỊCH VỤ DỊCH & BỘ NHỚ ĐỆM ---
    with tab_models:
        st.subheader("1. Mô hình NLP Cục bộ Chính (`mDeBERTa-v3`)")
        st.dataframe(get_model_catalog_table(), width="stretch", hide_index=True)

        st.subheader("2. Mô hình Dịch Cục bộ Dự phòng (`Helsinki-NLP Opus-MT`)")
        st.caption(
            "Chỉ được tải tự động khi `googletrans` gặp lỗi (HTTP 403/429 hoặc mất mạng) "
            "hoặc khi người dùng chủ động chọn chế độ dịch cục bộ ở thanh bên."
        )
        st.dataframe(get_translation_models_table(), width="stretch", hide_index=True)

        st.subheader("3. Trạng thái Dịch vụ Dịch máy & Cấu hình `.env`")
        cloud_cfg = get_cloud_translation_config_status()
        tc1, tc2, tc3 = st.columns(3)
        tc1.metric("googletrans (Miễn phí)", f"v{get_googletrans_package_version()}")
        tc2.metric("Cloud API Key (v2)", "Đã cấu hình" if cloud_cfg["v2_api_key_set"] else "Chưa đặt (Tùy chọn)")
        tc3.metric(
            "Cloud Service Account (v3)",
            "Sẵn sàng" if (cloud_cfg["v3_project_set"] and cloud_cfg["v3_credentials_file_exists"]) else "Chưa đặt (Tùy chọn)",
        )
        st.caption(
            "Khóa API / Service Account của Google Cloud Translation API (nếu dùng) được đọc từ biến môi trường hoặc tệp `.env` "
            "(xem mẫu `.env.example`) và không bao giờ lưu trong mã nguồn hay bài nộp."
        )

        st.subheader("4. Trạng thái Bộ nhớ đệm Cục bộ (`~/.cache/huggingface/hub`)")
        st.dataframe(inspect_local_cache(), width="stretch", hide_index=True)

        st.divider()
        st.subheader("🔎 Tìm kiếm Mô hình trên Hugging Face Hub (`huggingface_hub.HfApi`)")
        hc1, hc2, hc3 = st.columns([1.2, 1.2, 0.8])
        hub_tag = hc1.selectbox(
            "Tác vụ (pipeline_tag):",
            options=["zero-shot-classification", "translation", "text-classification", "token-classification"],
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
