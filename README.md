# LLM-RAG Research Paper Assistant

LLM-RAG Research Paper Assistant is a Retrieval-Augmented Generation (RAG) application that enables users to upload research papers in PDF format and interact with them using natural language. The application retrieves semantically relevant information from uploaded documents using FAISS and generates context-aware responses with Google's Gemini model.

---

## Overview

This project combines semantic retrieval and large language models to simplify research paper analysis. Users can upload a research paper, ask questions, generate summaries, and continue conversations through a multi-turn chat interface.

---

## Technologies Used

- Python
- Streamlit
- Google Gemini API
- FAISS
- Sentence Transformers (all-MiniLM-L6-v2)
- PyPDF2

---

## Key Features

- Upload and process research papers in PDF format
- Automatic text extraction from PDF documents
- Semantic retrieval using FAISS vector database
- Context-aware question answering using Gemini
- Multi-turn conversational interface
- Query rewriting for improved retrieval
- Research paper summarization
- Interactive Streamlit user interface

---

## Screenshots

### Home Page

![Home Page](screenshots/home-page.jpeg)

### Question Answering

![Question Answering](screenshots/output1.jpeg)

### Multi-turn Conversation

![Multi-turn Conversation](screenshots/multi-turn-chat.jpeg)

---

## Installation

Install the required dependencies.

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project directory and add your Gemini API key.

```env
GEMINI_API_KEY=YOUR_API_KEY
```

Run the application.

```bash
streamlit run app.py
```

---

## Note

Before running the application, create a `.env` file in the project directory and add your Gemini API key. The `.env` file is excluded from version control using `.gitignore` to keep your API key secure.