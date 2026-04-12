"""
API Client - Gọi Gemini RAG API
================================
Streamlit client demo kết nối đến LangServe API.
Mô phỏng cách mobile app hoặc web app khác gọi API.

Chạy: streamlit run api_client.py
(Yêu cầu api_server.py đang chạy ở port 8000)
"""

import requests
import streamlit as st

API_BASE = "http://localhost:8000"


def get_essay_response(topic: str) -> str:
    """Gọi API viết essay."""
    response = requests.post(
        f"{API_BASE}/gemini/essay/invoke",
        json={"input": {"topic": topic}}
    )
    return response.json()["output"]


def get_poem_response(topic: str) -> str:
    """Gọi API viết thơ."""
    response = requests.post(
        f"{API_BASE}/gemini/poem/invoke",
        json={"input": {"topic": topic}}
    )
    return response.json()["output"]


# --- Streamlit UI ---
st.set_page_config(page_title="Gemini API Client", page_icon="🌐")

st.title("🌐 Gemini API Client")
st.caption("Demo gọi LangServe API từ Streamlit (mô phỏng mobile/web app)")

st.info("⚠️ Đảm bảo `api_server.py` đang chạy: `python api_server.py`")

tab1, tab2 = st.tabs(["📝 Viết Essay", "🎵 Viết Thơ"])

with tab1:
    topic_essay = st.text_input("Chủ đề essay:", placeholder="Ví dụ: Trí tuệ nhân tạo")
    if topic_essay:
        with st.spinner("Đang gọi API /gemini/essay ..."):
            try:
                result = get_essay_response(topic_essay)
                st.markdown("### 📝 Kết quả:")
                st.markdown(result)
            except requests.ConnectionError:
                st.error("❌ Không kết nối được API! Hãy chạy `python api_server.py` trước.")
            except Exception as e:
                st.error(f"❌ Lỗi: {e}")

with tab2:
    topic_poem = st.text_input("Chủ đề bài thơ:", placeholder="Ví dụ: Con mèo")
    if topic_poem:
        with st.spinner("Đang gọi API /gemini/poem ..."):
            try:
                result = get_poem_response(topic_poem)
                st.markdown("### 🎵 Kết quả:")
                st.markdown(result)
            except requests.ConnectionError:
                st.error("❌ Không kết nối được API! Hãy chạy `python api_server.py` trước.")
            except Exception as e:
                st.error(f"❌ Lỗi: {e}")
