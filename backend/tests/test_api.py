"""API and pipeline tests with stubbed ML (no models or network)."""

from io import BytesIO

from unittest.mock import MagicMock



import pytest

from fastapi.testclient import TestClient



import main

import pipeline





@pytest.fixture

def client():

    return TestClient(main.app)





@pytest.fixture

def stub_pipeline(monkeypatch):

    monkeypatch.setattr(pipeline, "split_into_sentences", lambda text, **_: [text.strip()] or ["claim"])

    monkeypatch.setattr(pipeline, "chunk_document", lambda text: [text or "chunk"])

    monkeypatch.setattr(pipeline, "build_index", lambda chunks: MagicMock())

    monkeypatch.setattr(

        pipeline,

        "retrieve_top_k",

        lambda *args, **kwargs: [("source chunk text here enough", 0.9, "Pasted source")],

    )

    monkeypatch.setattr(

        pipeline,

        "best_evidence_sentence",

        lambda claim, ch: "evidence sentence here",

    )



    def fake_classify(sentence, source_chunk, **kwargs):

        if "contradiction" in sentence.lower():

            return {

                "label": "CONTRADICTION",

                "verdict": "HALLUCINATED",

                "confidence": 0.95,

                "probabilities": {"entailment": 0.02, "neutral": 0.03, "contradiction": 0.95},

                "probs": {"entailment": 0.02, "neutral": 0.03, "contradiction": 0.95},

            }

        if "ground" in sentence.lower():

            return {

                "label": "ENTAILMENT",

                "verdict": "GROUNDED",

                "confidence": 0.9,

                "probabilities": {"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05},

                "probs": {"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05},

            }

        return {

            "label": "NEUTRAL",

            "verdict": "UNSUPPORTED",

            "confidence": 0.7,

            "probabilities": {"entailment": 0.1, "neutral": 0.7, "contradiction": 0.2},

            "probs": {"entailment": 0.1, "neutral": 0.7, "contradiction": 0.2},

        }



    monkeypatch.setattr(pipeline, "classify", fake_classify)

    return fake_classify





def test_rewrite_false_skips_correction(stub_pipeline, monkeypatch):

    correction_calls = []



    def track_correction(*a, **k):

        correction_calls.append(1)

        return {

            "correction_status": "corrected",

            "corrected_text": "x",

            "correction_error": None,

            "final_text": "x",

            "rewritten": "x",

        }



    monkeypatch.setattr(pipeline, "attempt_correction", track_correction)



    result = pipeline.run_pipeline(

        "This is a contradiction claim for testing.",

        "source",

        rewrite=False,

    )

    assert correction_calls == []

    assert result["sentences"][0]["correction_status"] == "detection_only"

    assert result["sentences"][0]["verdict"] == result["sentences"][0]["original_verdict"]





def test_rewrite_true_contradiction_keeps_original(stub_pipeline, monkeypatch):

    monkeypatch.setattr(

        pipeline,

        "attempt_correction",

        lambda *a, **k: {

            "correction_status": "corrected",

            "corrected_text": "fixed grounded text",

            "correction_error": None,

            "final_text": "fixed grounded text",

            "rewritten": "fixed grounded text",

        },

    )



    result = pipeline.run_pipeline(

        "This is a contradiction claim for testing.",

        "source",

        rewrite=True,

    )

    sent = result["sentences"][0]

    assert sent["original_verdict"] == "HALLUCINATED"

    assert sent["final_text"] != sent["text"]





def test_analyze_non_streaming_original_trust(client, stub_pipeline, monkeypatch):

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



    response = client.post(

        "/analyze",

        json={

            "llm_output": "Neutral unsupported claim sentence here.",

            "source_text": "source document text",

            "stream": False,

            "rewrite": False,

        },

    )

    assert response.status_code == 200

    data = response.json()

    assert "original_trust_score" in data

    assert "overall_trust_score" in data

    assert "settings_used" in data

    assert data["original_trust_score"] == pytest.approx(

        max(0.0, 1.0 - data["sentences"][0]["original_risk_score"]), rel=1e-3

    )





def test_analyze_pdf_stream_false(client, stub_pipeline, monkeypatch):

    monkeypatch.setattr(main, "extract_text_from_pdf", lambda _: "PDF source text content")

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



    files = {"pdf_file": ("test.pdf", BytesIO(b"%PDF-1.4 minimal"), "application/pdf")}

    data = {"llm_output": "Neutral unsupported claim sentence here.", "stream": "false", "rewrite": "false"}



    response = client.post("/analyze-pdf", files=files, data=data)

    assert response.status_code == 200

    body = response.json()

    assert "sentences" in body

    assert "original_trust_score" in body

    assert "corrected_output" in body


