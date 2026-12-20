"""Server-side correction loop with NLI validation."""
from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional

from nli_classifier import classify
from rewriter import correct_claim
from text_utils import normalize_text, token_jaccard

ClassifyFn = Callable[..., Dict]
CorrectFn = Callable[..., Dict]

NOT_IN_SOURCE = "[NOT IN SOURCE]"
logger = logging.getLogger(__name__)


def _grounded_result_against_chunks(
    corrected: str,
    chunks: List[str],
    classify_fn: ClassifyFn,
) -> Optional[Dict]:
    for chunk in chunks:
        if not chunk or not chunk.strip():
            continue
        result = classify_fn(corrected, chunk)
        if result.get("verdict") == "GROUNDED":
            return result
    return None


def _reject_correction(
    original: str,
    corrected: str,
    original_was_grounded: bool,
) -> Optional[str]:
    if normalize_text(corrected) == normalize_text(original):
        return "corrected text equals original"
    if not original_was_grounded and token_jaccard(original, corrected) >= 0.9:
        return "corrected text too similar to original (Jaccard >= 0.9)"
    return None


def attempt_correction(
    claim: str,
    evidence_chunks: List[str],
    *,
    max_iterations: int = 3,
    original_was_grounded: bool = False,
    classify_fn: Optional[ClassifyFn] = None,
    correct_fn: Optional[CorrectFn] = None,
) -> Dict:
    """
    Try Gemini correction up to max_iterations; validate each attempt with NLI.
    Returns correction_status, corrected_text, correction_error, final_text, rewritten.
    """
    chunks = [c for c in evidence_chunks if c and c.strip()]
    feedback: Optional[str] = None
    classify_fn = classify_fn or classify
    correct_fn = correct_fn or correct_claim
    attempts = 0

    for attempt in range(max_iterations):
        attempts += 1
        try:
            result = correct_fn(claim, chunks, feedback=feedback)
        except Exception as exc:
            logger.exception("Correction attempt failed (%s): %s", type(exc).__name__, exc)
            return {
                "correction_status": "error",
                "corrected_text": None,
                "correction_error": f"{type(exc).__name__}: {exc}",
                "final_text": NOT_IN_SOURCE,
                "rewritten": NOT_IN_SOURCE,
                "iterations": attempts,
            }
        status = result.get("status")

        if status == "error":
            logger.error("Correction attempt failed: %s", result.get("error") or "Unknown correction error")
            return {
                "correction_status": "error",
                "corrected_text": None,
                "correction_error": result.get("error") or "Unknown correction error",
                "final_text": NOT_IN_SOURCE,
                "rewritten": NOT_IN_SOURCE,
                "iterations": attempts,
            }

        if status == "not_in_source":
            return {
                "correction_status": "removed_not_in_source",
                "corrected_text": None,
                "correction_error": None,
                "final_text": NOT_IN_SOURCE,
                "rewritten": NOT_IN_SOURCE,
                "iterations": attempts,
            }

        corrected = (result.get("text") or "").strip()
        if not corrected:
            feedback = "previous attempt was not supported by the source"
            continue

        reject_reason = _reject_correction(claim, corrected, original_was_grounded)
        if reject_reason:
            feedback = f"previous attempt was not supported by the source ({reject_reason})"
            continue

        validation = _grounded_result_against_chunks(corrected, chunks, classify_fn)
        if validation is None:
            feedback = "previous attempt was not supported by the source"
            continue

        return {
            "correction_status": "corrected",
            "corrected_text": corrected,
            "correction_error": None,
            "final_text": corrected,
            "rewritten": corrected,
            "iterations": attempts,
            "nli_result": validation,
        }

    return {
        "correction_status": "removed_not_in_source",
        "corrected_text": None,
        "correction_error": None,
        "final_text": NOT_IN_SOURCE,
        "rewritten": NOT_IN_SOURCE,
        "iterations": attempts,
    }
