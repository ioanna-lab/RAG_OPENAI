# Cloud Architecture RAG System
A complete RAG pipeline built with OpenAI native APIs, applied to the Software Architecture Lesson 11 slide deck (Cloud, SaaS, and Web).

## File Map
| File | Purpose |
|---|---|
| `rag_openai_native.py` | Core pipeline: PDF loading, chunking, embeddings, vector search, RAG query |
| `app.py` | Gradio chat UI wrapping the core pipeline |
| `lab_summary.md` | Design choices narrative (lab submission requirement) |
| `requirements.txt` | Python dependencies |
| `vector_store.json` | Generated on first run — cached embeddings (not committed to git) |
| `Software_Architecture_-_Lesson_11_Deck_-_Cloud.pdf` | Source document |

## Setup

```bash
# 1. Clone the repo and enter the directory
cd rag_openai_native

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create a .env file with your OpenAI key
echo "OPENAI_API_KEY=sk-..." > .env

# 4. Place the PDF in the same directory as the scripts
# (filename must match PDF_PATH in rag_openai_native.py)
```

## Running

**Core pipeline (CLI, runs example queries):**
```bash
python rag_openai_native.py
```

**Gradio UI:**
```bash
python app.py
# Opens at http://127.0.0.1:7860
```

On first run the script embeds the PDF and saves `vector_store.json`. Subsequent runs load from disk — no re-embedding, no extra API cost.

## How it works

```
PDF → extract text → chunk (400 chars, 50 overlap)
                           ↓
                    embed chunks (text-embedding-3-small)
                           ↓
                    in-memory vector store (numpy)
                           ↓
query → embed query → cosine similarity → top-k chunks
                                               ↓
                              format context + prompt → GPT-4o-mini
                                               ↓
                                         answer + citations
```

## Key design decisions
See `lab_summary.md` for the narrative. Code comments explain each decision inline.
