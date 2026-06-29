import os
import streamlit as st
import pdfplumber
from dotenv import load_dotenv
from dotenv import dotenv_values
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate

# ==================================================
# Setup
# ==================================================

st.set_page_config(page_title="Corrective RAG Assistant", page_icon="🔍", layout="wide")

load_dotenv()

env_path = os.path.join(os.path.dirname(__file__), ".env")
config = dotenv_values(env_path)

OPENAI_API_KEY = config.get("OPENAI_API_KEY")

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=OPENAI_API_KEY)

embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=OPENAI_API_KEY)

embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)

# ==================================================
# Helper
# ==================================================


def ask(prompt, **kwargs):

    chain = ChatPromptTemplate.from_template(prompt) | llm

    return chain.invoke(kwargs).content.strip()


# ==================================================
# PDF Reader
# ==================================================


def read_pdf(file):

    text = ""

    with pdfplumber.open(file) as pdf:

        for page in pdf.pages:

            text += (page.extract_text() or "") + "\n"

    return text


# ==================================================
# Vector Database
# ==================================================


def build_db(text):

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    ).split_text(text)

    return FAISS.from_texts(chunks, embeddings)


# ==================================================
# Retrieval
# ==================================================


def retrieve_context(question, db):

    docs = db.similarity_search(question, k=4)

    context = "\n\n".join(doc.page_content for doc in docs)

    quality = ask(
        """
        Determine whether the context is useful
        for answering the question.

        Question:
        {q}

        Context:
        {c}

        Reply ONLY:
        YES

        or

        NO
        """,
        q=question,
        c=context,
    ).upper()

    return docs, context, quality


# ==================================================
# Rewrite Question
# ==================================================


def rewrite_question(question):

    return ask(
        """
        Rewrite the question to improve retrieval.

        Use more formal wording and synonyms.

        Question:
        {q}

        Return ONLY the rewritten question.
        """,
        q=question,
    )


# ==================================================
# Generate Answer
# ==================================================


def generate_answer(question, context):

    return ask(
        """
        You are a document assistant.

        Use ONLY the context below.

        Answer ONLY the user's current question.

        Do not include examples.
        Do not answer multiple questions.
        Do not repeat the question.

        If the answer cannot be found,
        reply exactly:

        I could not find the answer in the document.

        Question:
        {q}

        Context:
        {c}

        Answer:
        """,
        q=question,
        c=context,
    )


# ==================================================
# Corrective RAG
# ==================================================


def corrective_rag(question, db):

    rewritten_question = None

    docs, context, quality = retrieve_context(question, db)

    if "NO" in quality:

        rewritten_question = rewrite_question(question)

        docs, context, quality = retrieve_context(rewritten_question, db)

    search_question = rewritten_question if rewritten_question else question

    answer = generate_answer(search_question, context)

    return (answer, quality, docs, rewritten_question)


# ==================================================
# UI
# ==================================================

st.header("🔍 Corrective RAG Assistant")

st.info(
    "Upload a PDF and ask questions. If retrieval quality is poor, the question will be rewritten automatically."
)

uploaded_file = st.file_uploader("📄 Upload PDF Document", type=["pdf"])

if uploaded_file:

    with st.spinner("📖 Reading PDF..."):
        text = read_pdf(uploaded_file)

    with st.spinner("🧠 Building Vector Database..."):
        db = build_db(text)

    st.success("✅ PDF Loaded Successfully")

    question = st.text_input("💬 Ask a Question")

    if st.button("🚀 Generate Answer"):

        if question:

            with st.spinner("Thinking..."):

                answer, quality, docs, rewritten_question = corrective_rag(question, db)

            tab1, tab2 = st.tabs(["📌 Answer", "📚 Source Chunks"])

            with tab1:

                st.subheader("Original Question")
                st.write(question)

                if rewritten_question:

                    st.subheader("🔄 Rewritten Question")

                    st.info(rewritten_question)

                st.subheader("Generated Answer")

                st.write(answer)

                st.subheader("Context Quality")

                if quality == "YES":
                    st.success("Relevant Context Retrieved")
                else:
                    st.warning("Low Quality Context Retrieved")

            with tab2:

                for i, doc in enumerate(docs, start=1):

                    with st.expander(f"Chunk {i}"):

                        st.write(doc.page_content)
