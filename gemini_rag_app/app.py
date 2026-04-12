import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

# ==========================================
# 1. LOAD ENV & INIT MODEL
# ==========================================
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

# --- LangSmith Tracing (Optional) ---
# Nếu có LANGCHAIN_API_KEY trong .env, tự động bật tracing
if os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")

# --- Streamlit Page Config ---
st.set_page_config(
    page_title="Gemini RAG Nâng Cao",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Hệ thống RAG Nâng Cao (Gemini + LCEL)")
st.caption("LangChain · Gemini 2.5 Flash · FAISS · Multi-Agent")

# --- Init Gemini Models ---
# Fix: gemini-1.5-flash đã bị deprecated → dùng gemini-2.5-flash
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")


# ==========================================
# 2. SIDEBAR - UPLOAD PDF
# ==========================================
with st.sidebar:
    st.header("📄 Nạp Tài Liệu PDF")

    uploaded_file = st.file_uploader("Tải lên file PDF", type=["pdf"])

    default_pdf = r"C:\Users\admin\Tai_lieu\detaikhoahoc\RAG\data\ghana.pdf"
    use_default = st.checkbox("Dùng file mặc định (ghana.pdf)", value=True)

    if st.button("🔄 Nạp / Cập nhật PDF", use_container_width=True):
        # Xóa vector store cũ để nạp lại
        if "vector_store" in st.session_state:
            del st.session_state["vector_store"]
        if "rag_chain" in st.session_state:
            del st.session_state["rag_chain"]
        if "agent_executor" in st.session_state:
            del st.session_state["agent_executor"]

    st.divider()
    st.header("⚙️ Cấu hình")

    chunk_size = st.slider("Chunk size", 500, 4000, 2000, step=100,
                           help="Gemini 2.5 hỗ trợ context cực lớn, nên chunk_size to hơn bình thường")
    chunk_overlap = st.slider("Chunk overlap", 100, 800, 400, step=50)
    top_k = st.slider("Số lượng chunks truy xuất (k)", 1, 10, 4)

    st.divider()
    langsmith_status = "✅ Đã bật" if os.getenv("LANGCHAIN_API_KEY") else "❌ Chưa cấu hình"
    st.info(f"**LangSmith Tracing:** {langsmith_status}")


# ==========================================
# 3. LOAD & VECTORIZE PDF
# ==========================================
def load_and_vectorize_pdf(file_path, chunk_size, chunk_overlap):
    """Đọc PDF, split chunks, tạo FAISS vector store."""
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    final_documents = text_splitter.split_documents(docs)

    vector_store = FAISS.from_documents(final_documents, embeddings)
    return vector_store, len(final_documents)


if "vector_store" not in st.session_state:
    pdf_path = None

    if uploaded_file is not None:
        # Lưu file upload vào temp
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            pdf_path = tmp.name
    elif use_default and os.path.exists(default_pdf):
        pdf_path = default_pdf

    if pdf_path:
        with st.spinner("⏳ Đang nạp PDF và tạo Vector Store..."):
            try:
                vector_store, num_chunks = load_and_vectorize_pdf(
                    pdf_path, chunk_size, chunk_overlap
                )
                st.session_state.vector_store = vector_store
                st.success(f"✅ Đã nạp thành công! ({num_chunks} chunks)")
            except Exception as e:
                st.error(f"❌ Lỗi: {e}")
    else:
        st.info("📌 Hãy tải PDF lên hoặc chọn file mặc định ở sidebar.")


# ==========================================
# 4. BUILD RAG CHAIN (LCEL)
# ==========================================
def format_docs(docs):
    """Format retrieved documents thành text."""
    return "\n\n".join(doc.page_content for doc in docs)


rag_prompt = ChatPromptTemplate.from_template(
"""Bạn là một trợ lý AI thông minh. Trả lời CHÍNH XÁC dựa trên context được cung cấp.
Nếu không có thông tin trong context, hãy nói: "Tôi không tìm thấy thông tin này trong tài liệu".
Trả lời bằng tiếng Việt nếu câu hỏi bằng tiếng Việt, và tiếng Anh nếu câu hỏi bằng tiếng Anh.

<context>
{context}
</context>

Câu hỏi: {input}
"""
)

if "vector_store" in st.session_state and "rag_chain" not in st.session_state:
    retriever = st.session_state.vector_store.as_retriever(
        search_kwargs={"k": top_k}
    )

    # LCEL Chain: retriever | prompt | llm | parser
    # Fix: retriever cần nhận string thuần, không phải dict
    rag_chain = (
        {
            "context": (lambda x: x["input"]) | retriever | format_docs,
            "input": lambda x: x["input"],
        }
        | rag_prompt
        | llm
        | StrOutputParser()
    )

    st.session_state.rag_chain = rag_chain


# ==========================================
# 5. BUILD MULTI-SEARCH AGENT
# ==========================================
def build_agent():
    """Tạo Multi-Search Agent với Wikipedia, ArXiv, PDF tools (LangGraph)."""
    from langchain_community.tools import WikipediaQueryRun, ArxivQueryRun
    from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
    from langchain_core.tools import create_retriever_tool
    from langgraph.prebuilt import create_react_agent

    tools = []

    # Tool 1: Wikipedia
    try:
        wiki_wrapper = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=1000)
        wiki_tool = WikipediaQueryRun(api_wrapper=wiki_wrapper)
        tools.append(wiki_tool)
    except Exception:
        pass

    # Tool 2: ArXiv
    try:
        arxiv_wrapper = ArxivAPIWrapper(top_k_results=2, doc_content_chars_max=1000)
        arxiv_tool = ArxivQueryRun(api_wrapper=arxiv_wrapper)
        tools.append(arxiv_tool)
    except Exception:
        pass

    # Tool 3: PDF Vector Store (nếu đã nạp)
    if "vector_store" in st.session_state:
        retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 4})
        pdf_tool = create_retriever_tool(
            retriever,
            "pdf_search",
            "Tìm kiếm thông tin trong file PDF đã được nạp vào hệ thống. "
            "Sử dụng công cụ này khi người dùng hỏi về nội dung tài liệu PDF."
        )
        tools.append(pdf_tool)

    # System prompt cho agent
    system_message = (
        "Bạn là một trợ lý AI thông minh có khả năng sử dụng nhiều công cụ. "
        "Hãy tự động chọn công cụ phù hợp nhất để trả lời câu hỏi:\n"
        "- Dùng 'wikipedia' cho câu hỏi kiến thức chung, lịch sử, địa lý, nhân vật...\n"
        "- Dùng 'arxiv' cho câu hỏi về paper khoa học, nghiên cứu...\n"
        "- Dùng 'pdf_search' cho câu hỏi liên quan đến nội dung file PDF đã nạp.\n"
        "Trả lời bằng tiếng Việt nếu câu hỏi bằng tiếng Việt."
    )

    # Tạo agent bằng LangGraph prebuilt (thay cho AgentExecutor deprecated)
    agent_executor = create_react_agent(llm, tools, prompt=system_message)

    return agent_executor


# ==========================================
# 6. UI - TABS
# ==========================================
tab1, tab2 = st.tabs(["📖 RAG Chat (Hỏi đáp PDF)", "🔍 Multi-Agent (Tìm kiếm đa nguồn)"])

# --- TAB 1: RAG Chat ---
with tab1:
    st.markdown("### 💬 Hỏi đáp từ tài liệu PDF")
    st.markdown("Hệ thống sử dụng **LCEL chain**: `retriever | prompt | gemini-2.5-flash | parser`")

    user_query = st.text_input("Nhập câu hỏi về nội dung PDF:", key="rag_input",
                               placeholder="Ví dụ: Thủ đô của Ghana là gì?")

    if user_query:
        if "rag_chain" in st.session_state:
            with st.spinner("🤔 Đang tìm kiếm và phân tích..."):
                response = st.session_state.rag_chain.invoke({"input": user_query})

            st.markdown("### 📝 Trả lời:")
            st.markdown(response)

            # Hiển thị nguồn tham khảo
            with st.expander("📚 Xem các đoạn tham khảo (Retrieved Chunks)"):
                retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": top_k})
                ref_docs = retriever.invoke(user_query)
                for i, doc in enumerate(ref_docs):
                    st.markdown(f"**Chunk {i+1}** (Trang {doc.metadata.get('page', '?')}):")
                    st.text(doc.page_content[:500])
                    st.divider()
        else:
            st.warning("⚠️ Hệ thống chưa sẵn sàng. Hãy nạp PDF trước!")


# --- TAB 2: Multi-Agent ---
with tab2:
    st.markdown("### 🤖 Multi-Search Agent")
    st.markdown(
        "Agent tự động chọn công cụ phù hợp: "
        "**Wikipedia** · **ArXiv** · **PDF Vector Store**"
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("🌍 *Wikipedia*: Kiến thức chung")
    with col2:
        st.markdown("📄 *ArXiv*: Paper khoa học")
    with col3:
        st.markdown("📑 *PDF*: Tài liệu đã nạp")

    agent_query = st.text_input(
        "Nhập câu hỏi cho Agent:", key="agent_input",
        placeholder="Ví dụ: Transformer architecture là gì?"
    )

    if agent_query:
        with st.spinner("🔍 Agent đang suy luận và chọn công cụ..."):
            try:
                # Build agent mỗi lần để đảm bảo tools cập nhật
                agent_executor = build_agent()
                result = agent_executor.invoke(
                    {"messages": [("user", agent_query)]}
                )

                # LangGraph trả về messages list, lấy message cuối cùng
                last_msg = result["messages"][-1]
                # Gemini 2.5 có thể trả content dạng list of blocks thay vì string
                if isinstance(last_msg.content, list):
                    # Extract chỉ phần text từ các blocks
                    final_message = "\n".join(
                        block.get("text", "") for block in last_msg.content
                        if isinstance(block, dict) and block.get("text")
                    )
                else:
                    final_message = last_msg.content
                st.markdown("### 📝 Trả lời:")
                st.markdown(final_message)

            except Exception as e:
                st.error(f"❌ Lỗi Agent: {e}")