# Advanced Agentic RAG with LangGraph, Pinecone and DuckDuckGo

An agentic Retrieval-Augmented Generation (RAG) system that answers from a private knowledge base first, grades its own evidence, and falls back to live web search when the knowledge base is not enough. It runs entirely on free tools and has a Streamlit chat UI.

## How it works

```
User question
      |
   Router (LLM) --- direct ---------------------------> Direct answer
      |
     kb
      |
Retrieve from Pinecone (top 4 chunks)
      |
Grade KB evidence (LLM) --- good --> Generate answer from KB
      |
    weak
      |
Web search (DuckDuckGo)
      |
Grade web evidence (LLM) --- good --> Generate answer from web
      |
    weak
      |
Rewrite query (once) --> retry from the knowledge base
      |
Still weak --> "Insufficient evidence" answer (no guessing)
```

Every answer shows its source: private knowledge base, web search, direct answer, or insufficient evidence.

## Tech stack (all free)

| Component | Tool |
|---|---|
| Orchestration | LangGraph |
| LLM | Groq (free tier), `openai/gpt-oss-20b` |
| Vector database | Pinecone (free Starter tier) |
| Embeddings | `all-MiniLM-L6-v2` (local, 384 dimensions) |
| Web search | DuckDuckGo via `ddgs` (no API key) |
| UI | Streamlit |

## Project structure

```
config.py        Keys, LLM, embeddings and Pinecone retriever
ingest.py        Loads the document, splits it, embeds it, uploads to Pinecone
state.py         Graph state and structured outputs (router and grader)
nodes.py         All graph nodes (router, retriever, graders, generators)
graph.py         LangGraph wiring
main.py          Terminal chat for quick testing
app.py           Streamlit chat UI
requirements.txt Dependencies
```

## Setup (Windows)

**1. Clone and create a virtual environment**

```powershell
git clone https://github.com/YOUR_USERNAME/advanced-agentic-rag-pinecone.git
cd advanced-agentic-rag-pinecone
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**2. Get free API keys** (no card needed)

- Groq: console.groq.com
- Pinecone: pinecone.io (Starter plan)

**3. Create a `.env` file in the project folder**

```
GROQ_API_KEY=your_groq_key
PINECONE_API_KEY=your_pinecone_key
PINECONE_INDEX=agentic-rag
```

**4. Build the knowledge base (run once)**

```powershell
python ingest.py
```

**5. Run it**

```powershell
python main.py            # terminal chat
streamlit run app.py      # web UI at http://localhost:8501
```

## Example questions

- `Hi` gives a direct answer.
- `What is query rewriting in Agentic RAG?` is answered from the knowledge base.
- `What is the latest version of LangGraph?` falls back to web search.

## Credits and what I added

The core architecture follows the "Build Agentic RAG End-to-End From Scratch with LangGraph + Pinecone + Tavily" tutorial by DSwithBappy.

My changes:

- Replaced Tavily with free DuckDuckGo search, so no paid or keyed web search is needed
- Converted the notebook into a modular Python project (config, ingest, state, nodes, graph)
- Added a Streamlit chat UI that shows each agent step live
- Made ingestion re-runnable without creating duplicate vectors
- Added a fail-safe: if web search fails, the agent continues instead of crashing

## Planned improvements

- Router with a separate web route for current or general questions
- Hybrid search (dense plus BM25) with a cross-encoder reranker
- Answer citations and a hallucination check
- Evaluation set to measure answer quality

## Notes

The API keys live only in your local `.env` file, which is excluded from Git.