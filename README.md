# RAG - Gemini Advanced App

Dự án RAG (Retrieval-Augmented Generation) nâng cao sử dụng Google Gemini 2.5 Flash, LangChain và FAISS.

## Tính năng
- Đọc và xử lý tài liệu PDF.
- Truy vấn thông tin bằng mô hình Gemini mới nhất.
- Hỗ trợ Multi-Search Agent (Wikipedia, ArXiv).
- Tích hợp LangSmith để monitor.

## Cài đặt
1. Clone dự án.
2. Cài đặt thư viện: `pip install -r requirements.txt`.
3. Cấu hình file `.env` với `GOOGLE_API_KEY`.
4. Chạy app: `streamlit run gemini_rag_app/app.py`.
