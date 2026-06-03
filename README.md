# AI Multi Source Summarizer

A GenAI application built with Streamlit, LangChain, Groq and FAISS.

## Features

- PDF Summarization
- Website Summarization
- YouTube Summarization
- Automatic Summarization Chain Selection
  - Stuff
  - Refine
  - Map Reduce
- Question Answering
- FAISS Vector Store

---

## Installation

```bash
git clone https://github.com/sai-krishna-koleti/ai-multi-source-summarizer.git

cd ai-multi-source-summarizer
```

Create virtual environment:

```bash
python -m venv venv
```

Activate:

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create `.env`

```env
GROQ_API_KEY=your_key
```

---

## Run Application

```bash
streamlit run app.py
```

---

## Tech Stack

- Streamlit
- LangChain
- Groq
- FAISS
- HuggingFace Embeddings
- YouTube Loader
- PDF Loader
- URL Loader