"""FAISS-based semantic retrieval over source document chunks."""
from typing import List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

_embed_model = SentenceTransformer("all-MiniLM-L6-v2")

ChunkTuple = Tuple[str, str]


def chunk_document(text: str, chunk_size: int = 200, overlap: int = 50) -> List[str]:
    """Split source text into overlapping word-based chunks."""
    if not text or not text.strip():
        return []

    words = text.split()
    if not words:
        return []

    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end >= len(words):
            break
        start += chunk_size - overlap

    return chunks if chunks else [" ".join(words)]


def chunk_labeled_documents(
    documents: List[Tuple[str, str]],
    chunk_size: int = 200,
    overlap: int = 50,
) -> List[ChunkTuple]:
    """Chunk multiple labeled documents, preserving source labels per chunk."""
    labeled_chunks: List[ChunkTuple] = []
    for text, label in documents:
        for chunk in chunk_document(text, chunk_size, overlap):
            labeled_chunks.append((chunk, label))
    return labeled_chunks


def build_index(chunk_tuples: List[ChunkTuple]) -> faiss.IndexFlatIP:
    """Embed labeled chunks and build a FAISS inner-product index."""
    if not chunk_tuples:
        dim = _embed_model.get_sentence_embedding_dimension()
        return faiss.IndexFlatIP(dim)

    texts = [chunk for chunk, _ in chunk_tuples]
    embeddings = _embed_model.encode(texts, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def retrieve_top_k(
    sentence: str,
    index: faiss.IndexFlatIP,
    chunk_tuples: List[ChunkTuple],
    k: int = 3,
) -> List[Tuple[str, float, str]]:
    """Return top-k chunks with cosine similarity scores and source labels."""
    if not chunk_tuples or index.ntotal == 0:
        return []

    query = _embed_model.encode([sentence], normalize_embeddings=True)
    query = np.asarray(query, dtype=np.float32)
    k = min(k, len(chunk_tuples))
    scores, indices = index.search(query, k)

    results: List[Tuple[str, float, str]] = []
    for idx, score in zip(indices[0], scores[0]):
        if 0 <= idx < len(chunk_tuples):
            chunk, label = chunk_tuples[idx]
            results.append((chunk, float(score), label))

    return results
