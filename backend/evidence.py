"""Evidence relation labels and best supporting sentence within a chunk."""
from __future__ import annotations

from typing import List, Optional

from retriever import _embed_model
from sentence_splitter import split_into_sentences

_VERDICT_TO_RELATION = {
    "GROUNDED": "supports",
    "HALLUCINATED": "contradicts",
    "UNSUPPORTED": "not_mentioned",
}


def evidence_relation_from_verdict(verdict: str) -> str:
    return _VERDICT_TO_RELATION.get(verdict, "not_mentioned")


def best_evidence_sentence(claim: str, chunk: str) -> str:
    """Return the chunk sub-sentence most similar to the claim (MiniLM cosine)."""
    if not chunk or not chunk.strip():
        return ""
    sents = split_into_sentences(chunk, keep_short_factual=True)
    if not sents:
        sents = [chunk.strip()]
    texts = sents + [claim]
    emb = _embed_model.encode(texts, normalize_embeddings=True)
    claim_vec = emb[-1]
    best_idx = 0
    best_score = -1.0
    for i in range(len(sents)):
        score = float((emb[i] * claim_vec).sum())
        if score > best_score:
            best_score = score
            best_idx = i
    return sents[best_idx]


def default_source_label(source_documents: Optional[List] = None, explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    return "Pasted source"
