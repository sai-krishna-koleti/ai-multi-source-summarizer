import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq

from utils.loaders import (
    load_pdf,
    load_youtube,
    load_website
)

from utils.summarizer import (
    generate_summary
)

from utils.vectorstore import (
    create_vectorstore,
    ask_question
)

load_dotenv()

# ---------------------------------
# PAGE CONFIG
# ---------------------------------

st.set_page_config(
    page_title="AI Multi Source Summarizer",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI Multi Source Summarizer")
st.markdown(
    """
    Upload PDFs, summarize websites,
    summarize YouTube videos and ask questions.
    """
)

# ---------------------------------
# API KEY
# ---------------------------------

groq_api_key = os.getenv("GROQ_API_KEY") or st.secrets["GROQ_API_KEY"]

if not groq_api_key:
    st.error("GROQ_API_KEY not found")
    st.stop()

# ---------------------------------
# LLM
# ---------------------------------

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    groq_api_key=groq_api_key
)

# ---------------------------------
# SIDEBAR
# ---------------------------------

st.sidebar.header("Settings")


summary_length = st.sidebar.selectbox(
    "Summary Length",
    [
        "Short",
        "Medium",
        "Detailed"
    ]
)

# ---------------------------------
# SOURCE TYPE
# ---------------------------------

source = st.radio(
    "Choose Input Source",
    [
        "PDF",
        "Website",
        "YouTube"
    ]
)

docs = None

# ---------------------------------
# PDF
# ---------------------------------

if source == "PDF":

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    if uploaded_file:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp:

            tmp.write(uploaded_file.read())
            pdf_path = tmp.name

        docs = load_pdf(pdf_path)

# ---------------------------------
# WEBSITE
# ---------------------------------

elif source == "Website":

    url = st.text_input("Website URL")

    if url:
        docs = load_website(url)

# ---------------------------------
# YOUTUBE
# ---------------------------------

else:

    url = st.text_input("YouTube URL")

    if url:
        try:
            docs = load_youtube(url)

        except Exception as e:
            st.error(f"Unable to load YouTube video: {str(e)}")
    

# ---------------------------------
# SUMMARIZE
# ---------------------------------

if docs:

    if st.button("Generate Summary"):

        with st.spinner("Generating summary..."):

            summary = generate_summary(
                docs=docs,
                llm=llm,
                summary_length=summary_length
            )

            st.session_state.summary = summary
            st.session_state.docs = docs

if "summary" in st.session_state:

    st.subheader("Summary")

    st.write(st.session_state.summary)

# ---------------------------------
# QA SECTION
# ---------------------------------

if "docs" in st.session_state:

    st.divider()

    st.subheader("Ask Questions")

    if "vectordb" not in st.session_state:

        with st.spinner("Creating vector store..."):

            st.session_state.vectordb = create_vectorstore(
                st.session_state.docs
            )

    question = st.text_input(
        "Ask a question from the content"
    )

    if st.button("Ask") and question:

        with st.spinner("Thinking..."):

            answer = ask_question(
                question=question,
                llm=llm,
                vectordb=st.session_state.vectordb
            )

            st.success(answer)