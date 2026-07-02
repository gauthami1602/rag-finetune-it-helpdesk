"""
Basic RAG pipeline:
  1. Load documents (JSON knowledge base, or swap in your own Kaggle CSV)
  2. Chunk them
  3. Embed chunks with a small sentence-transformer
  4. Store in a local FAISS index
  5. Retrieve top-k chunks for a query
  6. Feed retrieved context + query into an LLM for the final answer

Run standalone:  python rag/rag_pipeline.py
"""

import json
import os
from dataclasses import dataclass

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base.json")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 300          # characters per chunk
CHUNK_OVERLAP = 50        # characters of overlap between chunks
TOP_K = 3                 # number of chunks to retrieve per query


@dataclass
class Chunk:
    doc_id: int
    title: str
    text: str


def load_documents(path: str = DATA_PATH) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Simple sliding-window character chunker. Good enough for small docs."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def build_chunks(documents: list[dict]) -> list[Chunk]:
    chunks = []
    for doc in documents:
        for piece in chunk_text(doc["content"]):
            chunks.append(Chunk(doc_id=doc["id"], title=doc["title"], text=piece))
    return chunks


class RagIndex:
    """Wraps embedding model + FAISS index + chunk metadata."""

    def __init__(self, embed_model_name: str = EMBED_MODEL_NAME):
        print(f"Loading embedding model: {embed_model_name} ...")
        self.embedder = SentenceTransformer(embed_model_name)
        self.chunks: list[Chunk] = []
        self.index: faiss.Index | None = None

    def build(self, chunks: list[Chunk]):
        self.chunks = chunks
        texts = [c.text for c in chunks]
        print(f"Embedding {len(texts)} chunks ...")
        embeddings = self.embedder.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        embeddings = embeddings.astype("float32")

        # Normalize for cosine similarity via inner product
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        print(f"FAISS index built with {self.index.ntotal} vectors (dim={dim}).")

    def save(self, index_path: str, meta_path: str):
        faiss.write_index(self.index, index_path)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump([c.__dict__ for c in self.chunks], f)

    def load(self, index_path: str, meta_path: str):
        self.index = faiss.read_index(index_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.chunks = [Chunk(**c) for c in raw]

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[tuple[Chunk, float]]:
        q_emb = self.embedder.encode([query], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(q_emb)
        scores, indices = self.index.search(q_emb, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results


def build_prompt(query: str, retrieved: list[tuple[Chunk, float]]) -> str:
    context_blocks = "\n\n".join(
        f"[Source: {c.title}]\n{c.text}" for c, _ in retrieved
    )
    prompt = (
        "You are a helpful IT support assistant. Answer the user's question using ONLY the "
        "context provided below. If the answer isn't in the context, say you don't know.\n\n"
        f"Context:\n{context_blocks}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )
    return prompt


def main():
    documents = load_documents()
    chunks = build_chunks(documents)
    print(f"Loaded {len(documents)} documents -> {len(chunks)} chunks")

    rag = RagIndex()
    rag.build(chunks)

    # Save index for reuse (e.g. from Colab or a future run)
    os.makedirs(os.path.join(os.path.dirname(__file__), "..", "data", "index"), exist_ok=True)
    index_path = os.path.join(os.path.dirname(__file__), "..", "data", "index", "faiss.index")
    meta_path = os.path.join(os.path.dirname(__file__), "..", "data", "index", "meta.json")
    rag.save(index_path, meta_path)
    print(f"Saved index to {index_path}")

    # Quick manual test
    test_queries = [
        "How do I reset my PIN?",
        "My VPN won't connect, what do I do?",
        "How do I report a phishing email?",
    ]
    for q in test_queries:
        print("\n" + "=" * 80)
        print(f"QUERY: {q}")
        results = rag.retrieve(q)
        for c, score in results:
            print(f"  [{score:.3f}] {c.title}: {c.text[:80]}...")
        prompt = build_prompt(q, results)
        print("\n--- Prompt that would be sent to the LLM ---")
        print(prompt[:500] + "...")


if __name__ == "__main__":
    main()
