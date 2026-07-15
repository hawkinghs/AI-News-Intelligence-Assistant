import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

# -----------------------------
# Utility Imports
# -----------------------------
from utils.loader import load_pdf, load_url
from utils.splitter import split_documents
from utils.embeddings import get_embeddings
from utils.vectorstore import create_vector_store
from utils.llm import get_llm
from utils.helper import docs_to_text

from utils.prompts import (
    SUMMARY_PROMPT,
    SENTIMENT_PROMPT,
    KEYWORD_PROMPT,
    ENTITY_PROMPT,
)

from utils.chains import (
    summarize,
    sentiment,
    keywords,
    entities,
    answer_question,
)

# -----------------------------
# Load Environment
# -----------------------------
load_dotenv()

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI News Intelligence Assistant",
    page_icon="📰",
    layout="wide",
)

# -----------------------------
# Session State
# -----------------------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "llm" not in st.session_state:
    st.session_state.llm = None

if "article_text" not in st.session_state:
    st.session_state.article_text = ""

if "document_loaded" not in st.session_state:
    st.session_state.document_loaded = False

# -----------------------------
# Title
# -----------------------------
st.title("📰 AI News Intelligence Assistant")

st.markdown(
"""
Upload a **News PDF** or provide a **News URL**.

The application can:

- 📄 Summarize Articles
- 😊 Detect Sentiment
- 🔑 Extract Keywords
- 👤 Extract Named Entities
- 💬 Answer Questions
"""
)

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("News Source")

source = st.sidebar.radio(
    "Choose Source",
    [
        "PDF",
        "URL"
    ]
)

# -----------------------------
# PDF Upload
# -----------------------------
docs = None

if source == "PDF":

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    if uploaded_file is not None:

        with st.spinner("Loading PDF..."):

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(uploaded_file.read())

                pdf_path = temp_file.name

            docs = load_pdf(pdf_path)

# -----------------------------
# URL Loader
# -----------------------------
else:

    url = st.text_input(
        "Enter News URL"
    )

    if st.button("Load URL"):

        if url.strip():

            with st.spinner("Loading URL..."):

                docs = load_url(url)

# -----------------------------
# Process Documents
# -----------------------------
if docs is not None:

    with st.spinner("Processing Article..."):

        text = docs_to_text(docs)

        chunks = split_documents(docs)

        embedding_model = get_embeddings()

        vector_store = create_vector_store(
            chunks,
            embedding_model
        )

        llm = get_llm()

        st.session_state.vector_store = vector_store
        st.session_state.llm = llm
        st.session_state.article_text = text
        st.session_state.document_loaded = True

    st.success("Article Loaded Successfully ✅")
    
    # ============================================================
# MAIN FEATURES
# ============================================================

if st.session_state.document_loaded:

    st.divider()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📝 Summary",
            "😊 Sentiment",
            "🔑 Keywords",
            "👤 Named Entities",
            "💬 Ask AI"
        ]
    )

    # =======================================================
    # SUMMARY
    # =======================================================

    with tab1:

        st.subheader("News Summary")

        if st.button(
            "Generate Summary",
            use_container_width=True
        ):

            with st.spinner("Generating Summary..."):

                summary = summarize(

                    st.session_state.llm,

                    SUMMARY_PROMPT,

                    st.session_state.article_text

                )

            st.success("Summary Generated")

            st.write(summary)

    # =======================================================
    # SENTIMENT
    # =======================================================

    with tab2:

        st.subheader("Sentiment Analysis")

        if st.button(
            "Analyze Sentiment",
            use_container_width=True
        ):

            with st.spinner("Analyzing..."):

                result = sentiment(

                    st.session_state.llm,

                    SENTIMENT_PROMPT,

                    st.session_state.article_text

                )

            st.success("Analysis Complete")

            st.write(result)

    # =======================================================
    # KEYWORDS
    # =======================================================

    with tab3:

        st.subheader("Keyword Extraction")

        if st.button(
            "Extract Keywords",
            use_container_width=True
        ):

            with st.spinner("Extracting Keywords..."):

                result = keywords(

                    st.session_state.llm,

                    KEYWORD_PROMPT,

                    st.session_state.article_text

                )

            st.success("Keywords Extracted")

            st.write(result)

    # =======================================================
    # NAMED ENTITIES
    # =======================================================

    with tab4:

        st.subheader("Named Entity Recognition")

        if st.button(
            "Extract Entities",
            use_container_width=True
        ):

            with st.spinner("Finding Entities..."):

                result = entities(

                    st.session_state.llm,

                    ENTITY_PROMPT,

                    st.session_state.article_text

                )

            st.success("Entities Extracted")

            st.write(result)
            

    # =======================================================
    # QUESTION ANSWERING
    # =======================================================

    with tab5:

        st.subheader("💬 Chat with News")

        # -----------------------------
        # Chat History
        # -----------------------------
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        question = st.text_input(
            "Ask anything about this news article",
            placeholder="Example: Who is mentioned in the article?"
        )

        col1, col2 = st.columns([1, 1])

        with col1:

            ask = st.button(
                "Ask Question",
                use_container_width=True
            )

        with col2:

            clear = st.button(
                "Clear Chat",
                use_container_width=True
            )

        # -----------------------------
        # Clear Chat
        # -----------------------------
        if clear:
            st.session_state.chat_history = []
            st.rerun()

        # -----------------------------
        # Ask Question
        # -----------------------------
        if ask:

            if question.strip() == "":
                st.warning("Please enter a question.")

            else:

                with st.spinner("Searching article..."):

                    answer = answer_question(
                        st.session_state.vector_store,
                        st.session_state.llm,
                        question
                    )

                st.session_state.chat_history.append(
                    {
                        "question": question,
                        "answer": answer
                    }
                )

        # -----------------------------
        # Display Chat History
        # -----------------------------
        if st.session_state.chat_history:

            st.divider()

            for chat in reversed(st.session_state.chat_history):

                with st.chat_message("user"):
                    st.write(chat["question"])

                with st.chat_message("assistant"):
                    st.write(chat["answer"])


# =======================================================
# Footer
# =======================================================

st.divider()

st.caption(
    "📰 AI News Intelligence Assistant | "
    "LangChain • Gemini • FAISS • Streamlit"
)