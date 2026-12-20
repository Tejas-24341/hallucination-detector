"""Iteratively correct and verify non-grounded sentences."""
from typing import Dict, List, Optional, Tuple

import faiss

from config import PipelineConfig
from correction import attempt_correction
from nli_classifier import classify
from retriever import ChunkTuple, retrieve_top_k

RetrievalHit = Tuple[str, float, str]


def verify_and_fix(
    sentence: str,
    index: faiss.IndexFlatIP,
    chunk_tuples: List[ChunkTuple],
    max_iterations: int = 3,
    config: Optional[PipelineConfig] = None,
    initial_retrieval: Optional[List[RetrievalHit]] = None,
    initial_nli: Optional[Dict] = None,
) -> Dict:
    """Classify a sentence and NLI-validate corrections for every non-grounded verdict."""
    cfg = config or PipelineConfig.from_env()
    retrieved = (
        initial_retrieval
        if initial_retrieval is not None
        else retrieve_top_k(sentence, index, chunk_tuples, k=3)
    )
    if retrieved:
        best_chunk, retrieval_score, source_label = retrieved[0]
    else:
        best_chunk, retrieval_score, source_label = "", 0.0, "Pasted source"

    result = initial_nli or classify(
        sentence,
        best_chunk if best_chunk else " ",
        **cfg.classify_kwargs(),
    )
    if result["verdict"] == "GROUNDED":
        return {
            "text": sentence,
            "verified": True,
            "iterations": 0,
            "source_chunk": best_chunk,
            "source_label": source_label,
            "retrieval_score": retrieval_score,
            "correction_status": "not_needed",
            "corrected_text": None,
            "correction_error": None,
        }

    correction = attempt_correction(
        sentence,
        [hit[0] for hit in retrieved],
        max_iterations=max_iterations,
        original_was_grounded=False,
        classify_fn=lambda claim, chunk: classify(claim, chunk, **cfg.classify_kwargs()),
    )
    status = correction["correction_status"]
    corrected = correction.get("corrected_text")
    return {
        "text": corrected if status == "corrected" and corrected else "[NOT IN SOURCE]",
        "verified": status == "corrected",
        "iterations": correction.get("iterations", 0),
        "source_chunk": best_chunk,
        "source_label": source_label,
        "retrieval_score": retrieval_score,
        "correction_status": status,
        "corrected_text": corrected,
        "correction_error": correction.get("correction_error"),
    }
