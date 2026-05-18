# Contract Intelligence Dashboard

An enterprise-grade, Retrieval-Augmented Generation (RAG) powered dashboard designed to analyze 500+ page legal contracts instantly without hallucination. Built with Streamlit, LangChain, FAISS, and Groq.

## Features

- **Executive Summary**: Automatically extracts Key Risks, Important Dates, and Stakeholders.
- **Enterprise Q&A Deep-Dive**: Ask complex legal questions. The AI provides synthesized answers backed by step-by-step legal reasoning, exact quotes, and strict PDF page citations.
- **Advanced NLP Pipeline**: A highly structured data extraction pipeline (`Clause Detection → Semantic Classification → Canonical Mapping → Risk Scoring`) that outputs structured JSON and a color-coded Risk Dashboard.
- **Visual Analytics**: Interactive macro-level visualizations (Plotly) including Risk Heatmaps, Clause Distributions, Timeline Views, and Stakeholder Graphs.

## Architecture

1. **Document Processing** (`utils/document_processor.py`): PDF loading and recursive character text splitting.
2. **Vector Retrieval** (`utils/vector_store.py`): HuggingFace `sentence-transformers` for fast local semantic embeddings stored in FAISS.
3. **LLM Services** (`services/`): 
   - `llm_service.py`: Heavily constrained prompts designed to force structured JSON outputs, micro-citations, and anti-hallucination protocols.
   - `clause_analyzer.py`: Advanced pipeline for structured clause decomposition.
   - `analytics_service.py`: Generates macro-level contract metadata for Plotly visualizations.

## Setup & Installation

1. **Clone the repository**

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   
   # On Mac/Linux:
   source venv/bin/activate  
   
   # On Windows:
   .\venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**:
   Copy `.env.example` to `.env` and add your API keys.
   ```bash
   cp .env.example .env
   ```

## Running the Application

Launch the Streamlit dashboard locally:

```bash
streamlit run app.py
```
