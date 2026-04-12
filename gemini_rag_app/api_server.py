"""
LangServe API Server - Gemini RAG
=================================
Bọc Gemini model thành API độc lập bằng FastAPI + LangServe.
Có thể gọi từ mobile app, web app, hoặc bất kỳ client nào.

Chạy: python api_server.py
Docs: http://localhost:8000/docs
"""

from fastapi import FastAPI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langserve import add_routes
import uvicorn
import os
from dotenv import load_dotenv

# Load env
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

# --- Init Gemini Model ---
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)

# --- FastAPI App ---
app = FastAPI(
    title="Gemini RAG API Server",
    version="1.0",
    description="API Server sử dụng Google Gemini thay cho OpenAI. "
                "Hỗ trợ viết essay, thơ, và RAG queries."
)

# --- Route 1: Gemini trực tiếp (tương tự /openai trong bản gốc) ---
add_routes(
    app,
    llm,
    path="/gemini"
)

# --- Route 2: Essay Chain (LCEL) ---
prompt_essay = ChatPromptTemplate.from_template(
    "Viết một bài luận về chủ đề {topic} khoảng 200 từ. "
    "Viết bằng tiếng Việt, chuyên nghiệp và dễ hiểu."
)

essay_chain = prompt_essay | llm | StrOutputParser()

add_routes(
    app,
    essay_chain,
    path="/gemini/essay"
)

# --- Route 3: Poem Chain (LCEL) ---
prompt_poem = ChatPromptTemplate.from_template(
    "Viết một bài thơ về chủ đề {topic} cho trẻ em 5 tuổi. "
    "Khoảng 100 từ, vui nhộn và dễ nhớ. Viết bằng tiếng Việt."
)

poem_chain = prompt_poem | llm | StrOutputParser()

add_routes(
    app,
    poem_chain,
    path="/gemini/poem"
)


if __name__ == "__main__":
    print("🚀 Starting Gemini API Server...")
    print("📄 Docs: http://localhost:8000/docs")
    print("🔗 Endpoints:")
    print("   - POST /gemini/invoke        (Gemini trực tiếp)")
    print("   - POST /gemini/essay/invoke   (Viết essay)")
    print("   - POST /gemini/poem/invoke    (Viết thơ)")
    uvicorn.run(app, host="localhost", port=8000)
