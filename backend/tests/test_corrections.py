"""Correction flow, trust determinism, evidence, and health tests (stubbed ML)."""
from unittest.mock import MagicMock
from contextlib import nullcontext
from math import exp
from types import SimpleNamespace

import pytest

import main
import nli_classifier
import pipeline
import recursive_verify
import rewriter
from config import PipelineConfig
from correction import attempt_correction
from evidence import best_evidence_sentence
from evidence import evidence_relation_from_verdict
from hallucination_scorer import compute_risk_score
from fastapi.testclient import TestClient

KOHLI_SOURCE = (
    "Virat Kohli is an Indian cricketer. He has played for Royal Challengers Bengaluru."
)
KOHLI_FALSE = "Virat Kohli is the Prime Minister of India."
KOHLI_FIXED = "Virat Kohli is an Indian cricketer."


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def stub_retrieval(monkeypatch):
    chunk = KOHLI_SOURCE
    monkeypatch.setattr(pipeline, "split_into_sentences", lambda text, **_: [text.strip()])
    monkeypatch.setattr(pipeline, "chunk_document", lambda text: [text or chunk])
    monkeypatch.setattr(pipeline, "build_index", lambda chunks: MagicMock())
    monkeypatch.setattr(
        pipeline,
        "retrieve_top_k",
        lambda *a, **k: [(chunk, 0.85, "Pasted source")],
    )
    monkeypatch.setattr(
        pipeline,
        "best_evidence_sentence",
        lambda claim, ch: "Virat Kohli is an Indian cricketer.",
    )


def _nli_contradiction():
    return {
        "label": "CONTRADICTION",
        "verdict": "HALLUCINATED",
        "confidence": 0.92,
        "probabilities": {"entailment": 0.03, "neutral": 0.05, "contradiction": 0.92},
        "probs": {"entailment": 0.03, "neutral": 0.05, "contradiction": 0.92},
    }


def _nli_entailment():
    return {
        "label": "ENTAILMENT",
        "verdict": "GROUNDED",
        "confidence": 0.88,
        "probabilities": {"entailment": 0.88, "neutral": 0.07, "contradiction": 0.05},
        "probs": {"entailment": 0.88, "neutral": 0.07, "contradiction": 0.05},
    }


def test_correction_never_equals_original(monkeypatch):
    monkeypatch.setattr(
        "correction.correct_claim",
        lambda claim, chunks, feedback=None: {
            "status": "corrected",
            "text": KOHLI_FALSE,
            "error": None,
        },
    )
    out = attempt_correction(KOHLI_FALSE, [KOHLI_SOURCE], max_iterations=1)
    assert out["correction_status"] == "removed_not_in_source"
    assert out["final_text"] == "[NOT IN SOURCE]"


def test_correction_requires_nli_grounded(stub_retrieval, monkeypatch):
    calls = {"n": 0}

    def fake_classify(sentence, source_chunk, **kwargs):
        calls["n"] += 1
        if sentence == KOHLI_FIXED:
            return _nli_entailment()
        return _nli_contradiction()

    monkeypatch.setattr("correction.classify", fake_classify)
    monkeypatch.setattr(
        "correction.correct_claim",
        lambda claim, chunks, feedback=None: {
            "status": "corrected",
            "text": KOHLI_FIXED,
            "error": None,
        },
    )
    out = attempt_correction(KOHLI_FALSE, [KOHLI_SOURCE], max_iterations=3)
    assert out["correction_status"] == "corrected"
    assert out["corrected_text"] == KOHLI_FIXED


def test_ungrounded_correction_is_retried_then_removed(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "correction.correct_claim",
        lambda claim, chunks, feedback=None: calls.append(feedback)
        or {"status": "corrected", "text": KOHLI_FIXED, "error": None},
    )
    monkeypatch.setattr(
        "correction.classify",
        lambda sentence, chunk: {
            "verdict": "UNSUPPORTED",
            "label": "NEUTRAL",
        },
    )

    result = attempt_correction(KOHLI_FALSE, [KOHLI_SOURCE], max_iterations=3)
    assert result["correction_status"] == "removed_not_in_source"
    assert len(calls) == 3
    assert calls[1] == "previous attempt was not supported by the source"


def test_not_in_source_status(stub_retrieval, monkeypatch):
    monkeypatch.setattr(
        "correction.correct_claim",
        lambda *a, **k: {"status": "not_in_source", "text": None, "error": None},
    )
    out = attempt_correction(KOHLI_FALSE, [KOHLI_SOURCE])
    assert out["correction_status"] == "removed_not_in_source"


def test_gemini_error_status(stub_retrieval, monkeypatch):
    monkeypatch.setattr(
        "correction.correct_claim",
        lambda *a, **k: {"status": "error", "text": None, "error": "GEMINI_API_KEY missing"},
    )
    out = attempt_correction(KOHLI_FALSE, [KOHLI_SOURCE])
    assert out["correction_status"] == "error"
    assert "GEMINI" in out["correction_error"]


def test_gemini_exception_returns_visible_error(monkeypatch):
    def raise_gemini(*args, **kwargs):
        raise RuntimeError("Gemini unavailable")

    result = attempt_correction(
        KOHLI_FALSE,
        [KOHLI_SOURCE],
        correct_fn=raise_gemini,
    )
    assert result["correction_status"] == "error"
    assert result["correction_error"] == "RuntimeError: Gemini unavailable"
    assert result["final_text"] == "[NOT IN SOURCE]"


def test_correct_claim_uses_top_passages_and_json_generation(monkeypatch):
    captured = {}

    class FakeModel:
        def generate_content(self, prompt, generation_config):
            captured["prompt"] = prompt
            captured["generation_config"] = generation_config
            return SimpleNamespace(
                text='Result: {"status":"corrected","corrected":"Virat Kohli is an Indian cricketer."}'
            )

    monkeypatch.setattr(rewriter, "_api_key", "test-key")
    monkeypatch.setattr(rewriter, "_model", FakeModel())
    monkeypatch.setattr(
        rewriter.genai.types,
        "GenerationConfig",
        lambda **kwargs: kwargs,
    )

    result = rewriter.correct_claim(
        KOHLI_FALSE,
        ["passage one", "passage two", "passage three"],
        feedback="previous attempt was not supported by the source",
    )
    assert result == {
        "status": "corrected",
        "text": KOHLI_FIXED,
        "error": None,
    }
    assert "Using ONLY the source passages" in captured["prompt"]
    assert all(passage in captured["prompt"] for passage in ("passage one", "passage two", "passage three"))
    assert "previous attempt was not supported by the source" in captured["prompt"]
    assert captured["generation_config"] == {
        "temperature": 0.1,
        "response_mime_type": "application/json",
    }


def test_kohli_scenario_trust_and_correction(stub_retrieval, monkeypatch):
    def fake_classify(sentence, source_chunk, **kwargs):
        if "Prime Minister" in sentence:
            return _nli_contradiction()
        return _nli_entailment()

    monkeypatch.setattr(pipeline, "classify", fake_classify)
    monkeypatch.setattr("correction.classify", fake_classify)
    monkeypatch.setattr(
        "correction.correct_claim",
        lambda *a, **k: {"status": "corrected", "text": KOHLI_FIXED, "error": None},
    )
    result = pipeline.run_pipeline(KOHLI_FALSE, KOHLI_SOURCE, rewrite=True)
    sent = result["sentences"][0]
    assert sent["original_verdict"] == "HALLUCINATED"
    assert result["original_trust_score"] <= 0.5
    assert sent["final_text"] != KOHLI_FALSE
    assert KOHLI_FIXED in result["corrected_output"]


def test_original_trust_deterministic(stub_retrieval, monkeypatch):
    monkeypatch.setattr(pipeline, "classify", lambda s, c, **k: _nli_contradiction())
    monkeypatch.setattr(
        pipeline,
        "attempt_correction",
        lambda *a, **k: {
            "correction_status": "removed_not_in_source",
            "corrected_text": None,
            "correction_error": None,
            "final_text": "[NOT IN SOURCE]",
            "rewritten": "[NOT IN SOURCE]",
        },
    )
    request = {
        "llm_output": KOHLI_FALSE,
        "source_text": KOHLI_SOURCE,
        "stream": False,
        "rewrite": True,
    }
    client = TestClient(main.app)
    a = client.post("/analyze", json=request).json()
    b = client.post("/analyze", json=request).json()
    assert a["original_trust_score"] == b["original_trust_score"]


def test_rewrite_toggle_does_not_change_original_trust(stub_retrieval, monkeypatch):
    monkeypatch.setattr(pipeline, "classify", lambda s, c, **k: _nli_contradiction())
    monkeypatch.setattr(
        pipeline,
        "attempt_correction",
        lambda *a, **k: {
            "correction_status": "corrected",
            "corrected_text": KOHLI_FIXED,
            "correction_error": None,
            "final_text": KOHLI_FIXED,
            "rewritten": KOHLI_FIXED,
        },
    )
    on = pipeline.run_pipeline(KOHLI_FALSE, KOHLI_SOURCE, rewrite=True)
    off = pipeline.run_pipeline(KOHLI_FALSE, KOHLI_SOURCE, rewrite=False)
    assert on["original_trust_score"] == off["original_trust_score"]
    assert off["sentences"][0]["correction_status"] == "detection_only"


def test_evidence_relation_mapping():
    assert evidence_relation_from_verdict("GROUNDED") == "supports"
    assert evidence_relation_from_verdict("HALLUCINATED") == "contradicts"
    assert evidence_relation_from_verdict("UNSUPPORTED") == "not_mentioned"


def test_risk_v2_ordering_and_grounded_high_trust(stub_retrieval, monkeypatch):
    ent = compute_risk_score("ENTAILMENT", 0.9, 0.9, mode="v2")
    neu = compute_risk_score("NEUTRAL", 0.7, 0.5, mode="v2")
    con = compute_risk_score("CONTRADICTION", 0.9, 0.9, mode="v2")
    assert ent < neu < con

    monkeypatch.setattr(pipeline, "classify", lambda s, c, **k: _nli_entailment())
    grounded = pipeline.run_pipeline(KOHLI_FIXED, KOHLI_SOURCE, rewrite=False)
    assert grounded["original_trust_score"] >= 0.85


def test_health_gemini_fields(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert isinstance(data["gemini_configured"], bool)
    assert isinstance(data["gemini_model"], str)


def test_response_includes_new_fields(client, stub_retrieval, monkeypatch):
    monkeypatch.setattr(pipeline, "classify", lambda s, c, **k: _nli_contradiction())
    monkeypatch.setattr(
        pipeline,
        "attempt_correction",
        lambda *a, **k: {
            "correction_status": "detection_only",
            "corrected_text": None,
            "correction_error": None,
            "final_text": "[NOT IN SOURCE]",
            "rewritten": None,
        },
    )
    r = client.post(
        "/analyze",
        json={
            "llm_output": KOHLI_FALSE,
            "source_text": KOHLI_SOURCE,
            "stream": False,
            "rewrite": False,
        },
    )
    data = r.json()
    assert "settings_used" in data
    assert "corrected_output" in data
    s = data["sentences"][0]
    assert "correction_status" in s
    assert "evidence_relation" in s
    assert "nli_probs" in s


def test_pipeline_attempts_corrections_for_unsupported(stub_retrieval, monkeypatch):
    monkeypatch.setattr(pipeline, "classify", lambda s, c, **k: {
        "label": "NEUTRAL",
        "verdict": "UNSUPPORTED",
        "confidence": 0.8,
        "probs": {"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1},
    })
    calls = []

    def correction(*args, **kwargs):
        calls.append(args[0])
        return {
            "correction_status": "removed_not_in_source",
            "corrected_text": None,
            "correction_error": None,
            "final_text": "[NOT IN SOURCE]",
            "rewritten": "[NOT IN SOURCE]",
        }

    monkeypatch.setattr(pipeline, "attempt_correction", correction)
    result = pipeline.run_pipeline("An unsupported claim sentence for testing.", KOHLI_SOURCE)
    sentence = result["sentences"][0]
    assert calls == [sentence["text"]]
    assert sentence["correction_status"] == "removed_not_in_source"
    assert sentence["final_text"] == "[NOT IN SOURCE]"
    assert result["corrected_output"] == ""


def test_pipeline_error_never_uses_unverified_final_text(stub_retrieval, monkeypatch):
    monkeypatch.setattr(pipeline, "classify", lambda s, c, **k: _nli_contradiction())
    monkeypatch.setattr(
        pipeline,
        "attempt_correction",
        lambda *a, **k: {
            "correction_status": "error",
            "corrected_text": None,
            "correction_error": "RuntimeError: Gemini unavailable",
            "final_text": KOHLI_FALSE,
            "rewritten": KOHLI_FALSE,
        },
    )
    result = pipeline.run_pipeline(KOHLI_FALSE, KOHLI_SOURCE, rewrite=True)
    sentence = result["sentences"][0]
    assert sentence["correction_status"] == "error"
    assert sentence["correction_error"] == "RuntimeError: Gemini unavailable"
    assert sentence["final_text"] == "[NOT IN SOURCE]"
    assert result["corrected_output"] == ""


def test_recursive_verify_uses_verified_top_three_correction(monkeypatch):
    retrieved = [
        ("passage one", 0.9, "A"),
        ("passage two", 0.8, "B"),
        ("passage three", 0.7, "C"),
    ]
    monkeypatch.setattr(recursive_verify, "retrieve_top_k", lambda *a, **k: retrieved)
    monkeypatch.setattr(
        recursive_verify,
        "classify",
        lambda sentence, chunk, **kwargs: (
            _nli_contradiction() if sentence == KOHLI_FALSE else _nli_entailment()
        ),
    )
    correction_inputs = []
    monkeypatch.setattr(
        "correction.correct_claim",
        lambda claim, chunks, feedback=None: correction_inputs.append(chunks)
        or {"status": "corrected", "text": KOHLI_FIXED, "error": None},
    )

    result = recursive_verify.verify_and_fix(
        KOHLI_FALSE,
        MagicMock(),
        [("passage", "label")],
    )
    assert result["correction_status"] == "corrected"
    assert result["text"] == KOHLI_FIXED
    assert correction_inputs == [[hit[0] for hit in retrieved]]


def test_nli_classify_returns_temperature_scaled_probabilities(monkeypatch):
    class Scalar:
        def __init__(self, value):
            self.value = value

        def item(self):
            return self.value

    class Vector:
        def __init__(self, values):
            self.values = values

        def __truediv__(self, divisor):
            return Vector([v / divisor for v in self.values])

        def __getitem__(self, index):
            return Scalar(self.values[index])

    class FakeTorch:
        no_grad = staticmethod(nullcontext)

        @staticmethod
        def softmax(vector, dim=-1):
            values = [exp(v) for v in vector.values]
            total = sum(values)
            return Vector([value / total for value in values])

        @staticmethod
        def argmax(vector, dim=-1):
            return Scalar(max(range(len(vector.values)), key=vector.values.__getitem__))

    class FakeModel:
        config = SimpleNamespace(id2label={0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"})

        def __call__(self, **kwargs):
            return SimpleNamespace(logits=[Vector([0.0, 0.0, 2.0])])

    monkeypatch.setattr(nli_classifier, "torch", FakeTorch)
    monkeypatch.setattr(nli_classifier, "_model", FakeModel())
    monkeypatch.setattr(nli_classifier, "_tokenizer", lambda *args, **kwargs: {})
    monkeypatch.setattr(nli_classifier, "_ID2LABEL", {0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"})

    result = nli_classifier.classify("claim", "source", temperature=2.0)
    assert result["verdict"] == "HALLUCINATED"
    assert result["confidence"] == pytest.approx(result["probs"]["contradiction"])
    assert result["probs"] == result["probabilities"]
    assert result["probs"]["contradiction"] > result["probs"]["entailment"]
    thresholded = nli_classifier.classify(
        "claim",
        "source",
        temperature=2.0,
        tau_entail=0.4,
        tau_contradict=0.99,
    )
    assert thresholded["verdict"] == "UNSUPPORTED"
    assert thresholded["confidence"] == pytest.approx(
        thresholded["probs"]["contradiction"]
    )


def test_best_evidence_sentence_batches_embedding(monkeypatch):
    class FakeVector:
        def __init__(self, values):
            self.values = values

        def __mul__(self, other):
            return FakeVector([a * b for a, b in zip(self.values, other.values)])

        def sum(self):
            return sum(self.values)

    class FakeEmbeddings:
        def __init__(self, rows):
            self.rows = [FakeVector(row) for row in rows]

        def __getitem__(self, index):
            return self.rows[index]

    class FakeEmbedder:
        def __init__(self):
            self.calls = []

        def encode(self, texts, normalize_embeddings=True):
            self.calls.append((texts, normalize_embeddings))
            return FakeEmbeddings([
                [1.0, 0.0],
                [0.0, 1.0],
                [0.1, 0.9],
            ])

    embedder = FakeEmbedder()
    monkeypatch.setattr("evidence._embed_model", embedder)
    monkeypatch.setattr(
        "evidence.split_into_sentences",
        lambda chunk, **kwargs: ["First source sentence.", "Second source sentence."],
    )
    evidence = best_evidence_sentence("the claim", "First source sentence. Second source sentence.")
    assert evidence == "Second source sentence."
    assert len(embedder.calls) == 1
    assert embedder.calls[0][0] == [
        "First source sentence.",
        "Second source sentence.",
        "the claim",
    ]


def test_default_risk_mode_is_v2(monkeypatch):
    monkeypatch.delenv("RISK_MODE", raising=False)
    assert PipelineConfig.from_env().risk_mode == "v2"


def test_streaming_summary_includes_correction_fields(stub_retrieval, monkeypatch):
    monkeypatch.setattr(pipeline, "classify", lambda s, c, **k: _nli_contradiction())
    monkeypatch.setattr(
        pipeline,
        "attempt_correction",
        lambda *a, **k: {
            "correction_status": "removed_not_in_source",
            "corrected_text": None,
            "correction_error": None,
            "final_text": "[NOT IN SOURCE]",
            "rewritten": "[NOT IN SOURCE]",
        },
    )
    items = list(pipeline.run_pipeline_streaming(KOHLI_FALSE, KOHLI_SOURCE))
    summary = items[-1]
    assert summary["type"] == "summary"
    assert "corrected_output" in summary
    assert summary["removed_count"] == 1
    assert "settings_used" in summary
