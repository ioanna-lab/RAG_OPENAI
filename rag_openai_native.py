"""
RAG Pipeline using OpenAI Native APIs
Knowledge base: Software Architecture Lesson 11 - Cloud, SaaS, and Web
"""

import os
import re
import json
import numpy as np
from typing import List, Dict, Tuple
from dotenv import load_dotenv
from openai import OpenAI

# ---------------------------------------------------------------------------
# WHY: We load environment variables from a .env file so the API key never
# lives in the code itself. A golden rule — never hardcode secrets.
# ---------------------------------------------------------------------------
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ============================================================
# STEP 1: DOCUMENT LOADING AND CHUNKING
# ============================================================
# WHY: The PDF is a slide deck. Each slide is short and self-contained.
# We use a small chunk size (400 chars) with overlap (50 chars) so that
# concepts spanning two bullet points aren't split mid-thought.
# Overlap is the "glue" — the last 50 chars of chunk N appear again at
# the start of chunk N+1, preventing context loss at boundaries.

CHUNK_SIZE = 400       # characters per chunk
CHUNK_OVERLAP = 50     # overlap between consecutive chunks


def load_pdf_text(pdf_path: str) -> str:
    """
    Extract raw text from a PDF using pypdf.

    WHY pypdf: lightweight, pure Python, no system dependencies.
    For slide decks with clean text layers this is sufficient.
    If the PDF were scanned (image-only), we'd need OCR instead.
    """
    from pypdf import PdfReader

    reader = PdfReader(pdf_path)
    pages_text = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            # Tag each page so we can cite slide numbers later
            pages_text.append(f"[Slide {i + 1}]\n{text.strip()}")

    full_text = "\n\n".join(pages_text)
    print(f"Loaded {len(reader.pages)} pages, {len(full_text)} total characters")
    return full_text


def recursive_character_split(text: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Iterative character text splitter — tries natural boundaries first,
    falls back to hard slicing. No recursion = no stack overflow.

    WHY iterative instead of recursive: the original recursive version
    could infinite-loop when a single token was larger than chunk_size
    (e.g. a very long URL or run-on line with no separators).
    This version always terminates by falling back to hard character slicing.

    Split priority:
      1. Double newline (slide/paragraph boundary)
      2. Single newline (bullet boundary)
      3. Space (word boundary)
      4. Hard slice (last resort — guarantees termination)
    """
    if len(text) <= chunk_size:
        return [text]

    # Try separators in order; use the first one that appears in the text
    for sep in ["\n\n", "\n", " "]:
        if sep not in text:
            continue

        parts = text.split(sep)
        chunks = []
        current = ""

        for part in parts:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                # If a single part is already too big, hard-slice it
                if len(part) > chunk_size:
                    for i in range(0, len(part), chunk_size - overlap):
                        chunks.append(part[i:i + chunk_size])
                    current = ""
                else:
                    overlap_text = current[-overlap:] if overlap and current else ""
                    current = (overlap_text + sep + part) if overlap_text else part

        if current:
            chunks.append(current)

        return [c for c in chunks if c.strip()]

    # Hard fallback: no separators found at all, just slice
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size - overlap)]


def chunk_document(text: str) -> List[Dict]:
    """
    Chunk the full document text and return a list of chunk dicts.

    WHY store as dicts: each chunk carries its own metadata (index, source).
    When we retrieve a chunk later, we can show the user where it came from.
    This is what makes citations possible.
    """
    raw_chunks = recursive_character_split(text, CHUNK_SIZE, CHUNK_OVERLAP)

    chunks = []
    for i, chunk_text in enumerate(raw_chunks):
        # Extract slide number from the tag we inserted during loading
        slide_match = re.search(r"\[Slide (\d+)\]", chunk_text)
        slide_num = int(slide_match.group(1)) if slide_match else None

        chunks.append({
            "id": i,
            "text": chunk_text,
            "slide": slide_num,
            "char_count": len(chunk_text),
        })

    print(f"Created {len(chunks)} chunks (avg {sum(c['char_count'] for c in chunks) // len(chunks)} chars each)")
    return chunks


# ============================================================
# STEP 2: EMBEDDING GENERATION
# ============================================================
# WHY embeddings: raw text can't be compared mathematically.
# An embedding is a list of ~1536 numbers that encodes the *meaning*
# of a piece of text. Texts with similar meanings will have embeddings
# that point in similar directions in this 1536-dimensional space.
# That's what makes semantic search possible.

EMBEDDING_MODEL = "text-embedding-3-small"
# WHY text-embedding-3-small: strong performance, cheap ($0.02/1M tokens),
# and 1536 dimensions. text-embedding-3-large is more accurate but 3x the cost.
# For a lab / prototype, small is the right call.


def get_embeddings_batch(texts: List[str], batch_size: int = 100) -> List[List[float]]:
    """
    Generate embeddings in batches for efficiency.

    WHY batching: the OpenAI API accepts up to 2048 inputs per request.
    Batching reduces the number of HTTP round-trips, which speeds things up
    and reduces the chance of hitting rate limits.
    """
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch
        )
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)
        print(f"  Embedded {min(i + batch_size, len(texts))}/{len(texts)} chunks")

    return all_embeddings


def build_vector_store(chunks: List[Dict]) -> Dict:
    """
    Embed all chunks and build an in-memory vector store.

    WHY in-memory: for a lab with <1000 chunks, storing vectors in a numpy
    array is perfectly fine and avoids the complexity of Pinecone/Weaviate/FAISS.
    In production with millions of chunks, you'd use a proper vector DB.

    Returns a dict with:
      - chunks: original chunk dicts (for text and metadata)
      - embeddings: numpy array of shape (n_chunks, embedding_dim)
    """
    print("Generating embeddings...")
    texts = [c["text"] for c in chunks]
    embeddings = get_embeddings_batch(texts)

    # Convert to numpy for fast cosine similarity computation
    embeddings_array = np.array(embeddings)
    print(f"Vector store built: {embeddings_array.shape[0]} vectors of dimension {embeddings_array.shape[1]}")

    return {
        "chunks": chunks,
        "embeddings": embeddings_array,
    }


def save_vector_store(store: Dict, path: str = "vector_store.json"):
    """
    Persist the vector store to disk so we don't re-embed on every run.

    WHY save: embedding generation costs money and takes time.
    Saving to disk means we only pay once.
    """
    serializable = {
        "chunks": store["chunks"],
        "embeddings": store["embeddings"].tolist(),  # numpy → list for JSON
    }
    with open(path, "w") as f:
        json.dump(serializable, f)
    print(f"Vector store saved to {path}")


def load_vector_store(path: str = "vector_store.json") -> Dict:
    """Load a previously saved vector store."""
    with open(path, "r") as f:
        data = json.load(f)
    return {
        "chunks": data["chunks"],
        "embeddings": np.array(data["embeddings"]),  # list → numpy
    }


# ============================================================
# STEP 3: VECTOR SEARCH (COSINE SIMILARITY)
# ============================================================
# WHY cosine similarity: we measure the angle between the query embedding
# and each chunk embedding. A score of 1.0 means identical direction
# (same meaning), 0.0 means perpendicular (unrelated).
# We don't care about magnitude — only direction — so cosine is the right metric.


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity between two vectors.
    Formula: (A · B) / (|A| * |B|)
    """
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return dot / norm if norm > 0 else 0.0


def retrieve_top_k(query: str, store: Dict, k: int = 4) -> List[Dict]:
    """
    Find the k most semantically similar chunks to the query.

    Steps:
    1. Embed the query (same model as the chunks — CRITICAL)
    2. Compute cosine similarity vs every chunk embedding
    3. Return top-k chunks with their scores

    WHY embed the query with the same model: embeddings only make sense
    in the same vector space. Mixing models would be like comparing
    distances measured in metres with distances in miles.
    """
    # Embed the query
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=[query])
    query_embedding = np.array(response.data[0].embedding)

    # Compute similarity against all chunks at once (vectorized = fast)
    # store["embeddings"] shape: (n_chunks, dim)
    # query_embedding shape: (dim,)
    dot_products = np.dot(store["embeddings"], query_embedding)
    norms = np.linalg.norm(store["embeddings"], axis=1) * np.linalg.norm(query_embedding)
    similarities = dot_products / (norms + 1e-10)  # +epsilon avoids division by zero

    # Get indices of top-k scores (argsort gives ascending, so we reverse)
    top_k_indices = np.argsort(similarities)[::-1][:k]

    results = []
    for idx in top_k_indices:
        chunk = store["chunks"][idx].copy()
        chunk["similarity_score"] = float(similarities[idx])
        results.append(chunk)

    return results


# ============================================================
# STEP 4: RAG QUERY FUNCTION
# ============================================================
# This is where everything comes together.
# RAG = Retrieval-Augmented Generation
#   Retrieval: find the relevant chunks
#   Augmented: inject them into the prompt as context
#   Generation: let the LLM answer using that context


def format_context(retrieved_chunks: List[Dict]) -> str:
    """
    Format retrieved chunks into a readable context block for the prompt.

    WHY structured format: the LLM needs to clearly see where each piece
    of context comes from so it can attribute its answers correctly.
    """
    context_parts = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        slide_info = f"Slide {chunk['slide']}" if chunk.get("slide") else "Unknown slide"
        score = chunk.get("similarity_score", 0)
        context_parts.append(
            f"[Source {i} | {slide_info} | relevance: {score:.2f}]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(context_parts)


def rag_query(query: str, store: Dict, k: int = 4) -> Dict:
    """
    Full RAG pipeline: retrieve relevant chunks, then generate an answer.

    Returns a dict with:
      - answer: the LLM's response
      - sources: the chunks used (for citation)
      - query: the original question
    """
    # Step A: Retrieve
    retrieved = retrieve_top_k(query, store, k=k)
    context = format_context(retrieved)

    # Step B: Construct the prompt
    # WHY this system prompt: we instruct the model to ONLY use the provided
    # context. Without this constraint, the LLM might answer from its training
    # data and hallucinate details not in the document.
    # "If not in the context, say so" is the key guard against hallucination.
    system_prompt = """You are an expert teaching assistant for a software architecture course.
Answer questions using ONLY the context provided below from the course slides.
If the answer is not in the context, say: "I couldn't find that in the course material."
Always cite which slide(s) your answer comes from."""

    user_message = f"""Context from course slides:
{context}

Question: {query}

Answer concisely and clearly. Cite the slide number(s) at the end."""

    # Step C: Generate
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        # WHY gpt-4o-mini: cheap, fast, more than capable for Q&A over context.
        # gpt-4o would give slightly better synthesis but costs ~10x more.
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
        # WHY low temperature: we want factual, consistent answers from the
        # provided context — not creative variation. 0.2 adds tiny variation
        # so it doesn't sound robotic, but stays grounded.
        max_tokens=500,
    )

    answer = response.choices[0].message.content

    return {
        "query": query,
        "answer": answer,
        "sources": retrieved,
        "tokens_used": response.usage.total_tokens,
    }


# ============================================================
# MAIN: Build the index and run example queries
# ============================================================

def initialize_rag(pdf_path: str, store_path: str = "vector_store.json") -> Dict:
    """
    Build or load the vector store.

    WHY check for existing store: if we already embedded the document,
    no need to do it again. This saves time and API cost on subsequent runs.
    """
    if os.path.exists(store_path):
        print(f"Loading existing vector store from {store_path}...")
        return load_vector_store(store_path)
    else:
        print("Building vector store from scratch...")
        text = load_pdf_text(pdf_path)
        chunks = chunk_document(text)
        store = build_vector_store(chunks)
        save_vector_store(store, store_path)
        return store


def print_result(result: Dict):
    """Pretty-print a RAG result to the console."""
    print("\n" + "=" * 60)
    print(f"QUESTION: {result['query']}")
    print("-" * 60)
    print(f"ANSWER:\n{result['answer']}")
    print("-" * 60)
    print(f"SOURCES RETRIEVED ({len(result['sources'])} chunks):")
    for src in result["sources"]:
        slide = src.get("slide", "?")
        score = src.get("similarity_score", 0)
        preview = src["text"][:80].replace("\n", " ")
        print(f"  Slide {slide} (score: {score:.3f}) — {preview}...")
    print(f"Tokens used: {result['tokens_used']}")
    print("=" * 60)


if __name__ == "__main__":
    PDF_PATH = "Software_Architecture_-_Lesson_11_Deck_-_Cloud.pdf"
    STORE_PATH = "vector_store.json"

    # Build or load the vector store
    store = initialize_rag(PDF_PATH, STORE_PATH)

    # Example queries drawn from the document's content
    example_queries = [
        "What are the five characteristics of cloud computing?",
        "What is the difference between IaaS, PaaS, and SaaS?",
        "What are the 6 Rs of cloud migration?",
        "What is the API Gateway pattern and what problem does it solve?",
        "What are the pros and cons of serverless computing?",
    ]

    print("\nRunning example queries...\n")
    for query in example_queries:
        result = rag_query(query, store)
        print_result(result)
