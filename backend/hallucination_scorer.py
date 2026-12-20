"""Compute per-sentence hallucination risk from NLI and retrieval signals."""


def compute_risk_score(
    nli_label: str,
    confidence: float,
    retrieval_score: float,
    mode: str = "v2",
) -> float:
    """
    Compute risk score in [0.0, 1.0].
    Higher values indicate higher hallucination risk.
    """
    retrieval_score = max(0.0, min(1.0, retrieval_score))
    confidence = max(0.0, min(1.0, confidence))

    if mode == "v2":
        if nli_label == "CONTRADICTION" or nli_label == "HALLUCINATED":
            risk = 0.6 + 0.4 * confidence
        elif nli_label == "NEUTRAL" or nli_label == "UNSUPPORTED":
            risk = 0.35 + 0.30 * (1.0 - retrieval_score)
        else:
            risk = 0.5 * (1.0 - confidence)
        return float(max(0.0, min(1.0, risk)))

    if nli_label == "CONTRADICTION" or nli_label == "HALLUCINATED":
        risk = confidence * (1.0 - retrieval_score)
    elif nli_label == "NEUTRAL" or nli_label == "UNSUPPORTED":
        risk = 0.5 * (1.0 - retrieval_score)
    else:
        risk = 1.0 - confidence

    return float(max(0.0, min(1.0, risk)))
