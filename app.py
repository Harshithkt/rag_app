import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(page_title="PDF RAG Chat", page_icon="📄", layout="wide")

# ----------------------------
# PROMPT TEMPLATE
# ----------------------------
TEMPLATE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a helpful assistant that answers questions
using only the provided context.
If the answer cannot be found in the context,
say "I don't know based on the provided document."
Do not make up information.
""",
        ),
        (
            "human",
            """
Context:
{context}

Question:
{question}
""",
        ),
    ]
)


# ----------------------------
# CACHED RESOURCES
# ----------------------------
@st.cache_resource
def get_embedding_model():
    return MistralAIEmbeddings()


@st.cache_resource
def get_llm():
    return ChatMistralAI(model="mistral-small-2506")


def build_vectorstore_from_pdf(file_bytes: bytes, filename: str):
    """Save uploaded PDF to a temp file, split it, embed it, and build an
    in-memory (non-persistent) Chroma vectorstore scoped to this session."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        chunks = text_splitter.split_documents(docs)

        embeddings = get_embedding_model()

        # No persist_directory -> ephemeral, isolated per uploaded file/session.
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
        )
        return vectorstore, len(chunks)
    finally:
        os.remove(tmp_path)


def answer_question(retriever, llm, question: str) -> str:
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    final_prompt = TEMPLATE.invoke({"context": context, "question": question})
    response = llm.invoke(final_prompt)
    return response.content


# ----------------------------
# SESSION STATE
# ----------------------------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (role, content)
if "processed_filename" not in st.session_state:
    st.session_state.processed_filename = None


# ----------------------------
# SIDEBAR — UPLOAD & SETTINGS
# ----------------------------
with st.sidebar:
    st.header("📄 Upload a PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    k = st.slider("Number of chunks to retrieve (k)", min_value=1, max_value=10, value=3)
    lambda_mult = st.slider("MMR diversity (lambda_mult)", min_value=0.0, max_value=1.0, value=0.5)
    fetch_k = st.slider("fetch_k", min_value=k, max_value=30, value=max(10, k))

    if uploaded_file is not None:
        if st.session_state.processed_filename != uploaded_file.name:
            with st.spinner("Processing PDF: extracting text, chunking, and embedding..."):
                try:
                    vectorstore, num_chunks = build_vectorstore_from_pdf(
                        uploaded_file.getvalue(), uploaded_file.name
                    )
                    st.session_state.vectorstore = vectorstore
                    st.session_state.processed_filename = uploaded_file.name
                    st.session_state.chat_history = []
                    st.success(f"Processed '{uploaded_file.name}' into {num_chunks} chunks.")
                except Exception as e:
                    st.error(f"Failed to process PDF: {e}")
                    st.session_state.vectorstore = None

    if st.session_state.vectorstore is not None:
        st.session_state.retriever = st.session_state.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": k,
                "lambda_mult": lambda_mult,
                "fetch_k": fetch_k,
            },
        )
        st.caption(f"Active document: **{st.session_state.processed_filename}**")

    if st.button("Clear chat"):
        st.session_state.chat_history = []
        st.rerun()


# ----------------------------
# MAIN — CHAT UI
# ----------------------------
st.title("📄 Chat with your PDF")
st.caption("Upload a PDF in the sidebar, then ask questions about its content.")

if st.session_state.vectorstore is None:
    st.info("Please upload a PDF from the sidebar to get started.")
else:
    # Render existing chat history
    for role, content in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(content)

    # Chat input
    user_question = st.chat_input("Ask a question about the uploaded PDF...")

    if user_question:
        st.session_state.chat_history.append(("user", user_question))
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    llm = get_llm()
                    answer = answer_question(
                        st.session_state.retriever, llm, user_question
                    )
                except Exception as e:
                    answer = f"Error while generating answer: {e}"
                st.markdown(answer)

        st.session_state.chat_history.append(("assistant", answer))