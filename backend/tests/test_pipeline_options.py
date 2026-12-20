"""Tests for optional pipeline config (stubs only)."""
from unittest.mock import MagicMock

import pytest

import pipeline
from config import PipelineConfig
from hallucination_scorer import compute_risk_score


def test_risk_v2_ordering():
    ent = compute_risk_score("ENTAILMENT", 0.9, 0.9, mode="v2")
    neu = compute_risk_score("NEUTRAL", 0.7, 0.5, mode="v2")
    con = compute_risk_score("CONTRADICTION", 0.9, 0.9, mode="v2")
    assert ent < neu < con


def test_maxk_picks_entailing_second_chunk(monkeypatch):
    chunks = [
        ("neutral chunk one here", 0.95, "Source"),
        ("entail chunk two here", 0.85, "Source"),
        ("other chunk three here", 0.75, "Source"),
    ]
    monkeypatch.setattr(pipeline, "split_into_sentences", lambda text, **_: [text])
    monkeypatch.setattr(pipeline, "chunk_document", lambda text: [text])
    monkeypatch.setattr(pipeline, "build_index", lambda chunks: MagicMock())
    monkeypatch.setattr(pipeline, "retrieve_top_k", lambda *a, **k: chunks)

    def fake_classify(sentence, source_chunk, **kwargs):
        if "entail" in source_chunk:
            return {
                "label": "ENTAILMENT",
                "verdict": "GROUNDED",
                "confidence": 0.92,
                "probabilities": {"entailment": 0.92, "neutral": 0.05, "contradiction": 0.03},
            }
        return {
            "label": "NEUTRAL",
            "verdict": "UNSUPPORTED",
            "confidence": 0.8,
            "probabilities": {"entailment": 0.15, "neutral": 0.8, "contradiction": 0.05},
        }

    monkeypatch.setattr(pipeline, "classify", fake_classify)
    monkeypatch.setattr(
        pipeline,
        "attempt_correction",
        lambda *a, **k: {
            "correction_status": "detection_only",
            "corrected_text": None,
            "correction_error": None,
            "final_text": "x",
            "rewritten": None,
        },
    )
    monkeypatch.setattr(pipeline, "best_evidence_sentence", lambda c, ch: ch[:40])

    cfg = PipelineConfig(nli_pooling="maxk")
    result = pipeline.run_pipeline("claim sentence here", "source", rewrite=False, config=cfg)
    sent = result["sentences"][0]
    assert sent["verdict"] == "GROUNDED"
    assert "entail" in sent["source_chunk"]


def test_keep_short_factual(monkeypatch):
    from sentence_splitter import split_into_sentences

    class FakeSent:
        def __init__(self, text):
            self.text = text

    class FakeDoc:
        def __init__(self, sents):
            self.sents = sents

    def fake_nlp(text):
        return FakeDoc(
            [
                FakeSent("Built in 1925."),
                FakeSent("Too short."),
                FakeSent("This sentence has at least five words total."),
            ]
        )

    monkeypatch.setattr("sentence_splitter.nlp", fake_nlp)

    default = split_into_sentences("x", keep_short_factual=False)
    assert "Built in 1925." not in default
    assert "This sentence has at least five words total." in default

    kept = split_into_sentences("x", keep_short_factual=True)
    assert "Built in 1925." in kept
    assert "Too short." not in kept


def test_pasted_source_default_label():
    chunks = pipeline._prepare_chunk_tuples("hello world " * 30, None)
    assert chunks[0][1] == "Pasted source"

