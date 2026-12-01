# 🎓 Egyptian Universities RAG Chatbot

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FF6B6B)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![OpenRouter](https://img.shields.io/badge/LLM-DeepSeek%20via%20OpenRouter-6E56CF)

A **Retrieval-Augmented Generation (RAG)** assistant that answers questions about **public universities in Egypt**. It scrapes university pages, indexes them in a vector database, and grounds an LLM's answers in the retrieved text, citing its sources.

## Problem

Information about Egyptian public universities (faculties, locations, programs) is spread across many pages. A plain LLM tends to hallucinate these details. RAG keeps every answer tied to scraped, verifiable source pages.

## Architecture

```
universitiesegypt.com ──► scraping.py (requests + BeautifulSoup, Selenium for dynamic pages)
                                 │  universities.json
                                 ▼
               HuggingFace embeddings (all-MiniLM-L6-v2) ──► ChromaDB (chroma_db/)
                                                                  │ top-k similarity search
User question ──► RAG.py (Streamlit) ──► retrieved context + question ──► DeepSeek V3.1 (OpenRouter) ──► answer + sources
```

| Component | Choice |
|---|---|
| Data source | [universitiesegypt.com](https://www.universitiesegypt.com), public universities list |
| Scraping | `requests`, `BeautifulSoup`, headless `Selenium` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (runs locally) |
| Vector store | ChromaDB via `langchain-chroma` |
| LLM | `deepseek/deepseek-chat-v3.1` through the OpenRouter OpenAI-compatible API |
| UI | Streamlit |

## Setup

```bash
git clone https://github.com/ahmedashrafabdeltawab/egypt-universities-rag.git
cd egypt-universities-rag
pip install -r requirements.txt
cp .env.example .env        # add your OPENROUTER_API_KEY
```

## Usage

```bash
python scraping.py          # 1) scrape + build the Chroma index (needs Chrome for Selenium)
streamlit run RAG.py        # 2) ask questions
```

Example questions: *"Which faculties does Cairo University have?"*, *"Where is Mansoura University located?"*

## Project structure

```
├── scraping.py      # scrape university pages → universities.json → Chroma index
├── RAG.py           # Streamlit app: retrieve top-k chunks, generate grounded answer, show sources
├── requirements.txt
└── .env.example
```

## Limitations & future work

- The scraper depends on the website's HTML structure, so selectors may need updating.
- Add chunking with overlap and a re-ranker for better retrieval.
- Add an evaluation set (faithfulness / answer relevance).
- Support Arabic questions with a multilingual embedding model.

## Author

**Ahmed Ashraf AbdelTawab**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/ahmed-ashraf-aa00b5304) · [Kaggle](https://www.kaggle.com/ahmedashraf299)

MIT License.
