import streamlit as st
import tempfile
import os

from pptx import Presentation

# -------- LangChain Core --------
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

# -------- Embeddings (Free, Open-source) --------
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()
groq_api_key=os.getenv("GROQ_API_KEY")

# -------- LLM (Groq) --------
from langchain_groq import ChatGroq



# -------- Streamlit Config --------
st.set_page_config(page_title="Lecture Slides Chatbot", layout="wide")
st.title("📚 Lecture Slides RAG Chatbot")
st.write("Upload your lecture slides and ask questions")

# -------- Embeddings --------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------- LLM --------
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant",
    temperature=0
)

# ---------- File Upload ----------
uploaded_file = st.file_uploader(
    "Upload PDF or PPT file",
    type=["pdf", "pptx"]
)

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        file_path = tmp.name

    documents = []

    # -------- PDF --------
    if uploaded_file.name.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
        documents = loader.load()

    # -------- PPT --------
    elif uploaded_file.name.endswith(".pptx"):
        prs = Presentation(file_path)
        full_text = ""
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    full_text += shape.text + "\n"

        documents = [
            Document(
                page_content=full_text,
                metadata={"source": uploaded_file.name}
            )
        ]

    st.success("File uploaded and text extracted!")

    # -------- Text Splitting --------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        st.error("No text could be extracted.")
        st.stop()

    # -------- Vector Store --------
    st.info("Indexing documents... This may take a moment.")
    total = len(chunks)
    progress_text = st.empty()
    progress_bar = st.progress(0)

    # Initialize the index with the first chunk, then add the rest so we can show progress
    vectorstore = FAISS.from_documents([chunks[0]], embeddings)
    progress_bar.progress(max(1, int(1 / total * 100)))
    progress_text.text(f"Indexed 1 of {total} documents")

    for idx in range(1, total):
        vectorstore.add_documents([chunks[idx]])
        progress_bar.progress(max(1, int((idx + 1) / total * 100)))
        progress_text.text(f"Indexed {idx + 1} of {total} documents")

    progress_text.text("Indexing complete!")
    st.success("Indexing complete.")

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # -------- Answer Function (FIXED) --------
    def answer_with_retriever(query: str):
        # ✅ NEW LangChain way
        docs = retriever.invoke(query)

        context = "\n\n".join(doc.page_content for doc in docs)

        prompt = f"""
You are a helpful assistant.
Use the context below to answer the question.
If the answer is not in the context, say you don't know.

Context:
{context}

Question:
{query}
"""

        response = llm.invoke(prompt)
        return response.content

    # ---------- Question ----------
    query = st.text_input("Ask a question from the lecture slides")

    if query:
        answer = answer_with_retriever(query)
        st.subheader("🤖 Answer")
        st.write(answer)
