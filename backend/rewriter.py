"""Grounded claim correction via Gemini."""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import List, Optional

import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You correct claims using ONLY the provided source passages. "
    "Keep the same subject as the claim. Do not repeat unsupported parts of the claim."
)

_api_key = os.getenv("GEMINI_API_KEY", "")
_model_name = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
_model = None

if not _api_key:
    logger.warning("GEMINI_API_KEY is not set; correction will return error status.")
else:
    genai.configure(api_key=_api_key)
    _model = genai.GenerativeModel(
        _model_name,
        system_instruction=_SYSTEM_PROMPT,
    )


def gemini_configured() -> bool:
    return bool(_api_key and _model)


def gemini_model_name() -> str:
    return _model_name


def _parse_json_response(raw: str) -> dict:
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def correct_claim(
    claim: str,
    evidence_chunks: List[str],
    feedback: Optional[str] = None,
) -> dict:
    """
    Ask Gemini for a source-grounded correction.
    Returns {"status": "corrected"|"not_in_source"|"error", "text": str|None, "error": str|None}.
    """
    if not _api_key or not _model:
        return {
            "status": "error",
            "text": None,
            "error": "GEMINI_API_KEY missing",
        }

    passages = "\n\n".join(f"Passage {i + 1}:\n{c}" for i, c in enumerate(evidence_chunks) if c.strip())
    if not passages:
        return {"status": "not_in_source", "text": None, "error": None}

    prompt = (
        "Using ONLY the source passages, write ONE corrected sentence that keeps the same subject "
        "as the claim and states only what the passages say about that subject. "
        "Do not repeat any part of the claim that the passages do not support. "
        "If the passages say nothing about the subject, return status not_in_source.\n\n"
        f"Claim:\n{claim}\n\n"
        f"Source passages:\n{passages}\n"
    )
    if feedback:
        prompt += f"\nFeedback: {feedback}\n"
    prompt += '\nOutput JSON only: {"status": "corrected"|"not_in_source", "corrected": "<sentence>"}'

    try:
        try:
            gen_cfg = genai.types.GenerationConfig(
                temperature=0.1,
                response_mime_type="application/json",
            )
        except (AttributeError, TypeError):
            try:
                gen_cfg = genai.types.GenerationConfig(temperature=0.1)
            except AttributeError:
                gen_cfg = {"temperature": 0.1}

        response = _model.generate_content(prompt, generation_config=gen_cfg)
        raw = response.text.strip() if response.text else ""
        data = _parse_json_response(raw)
        status = (data.get("status") or "").lower()
        corrected = data.get("corrected") or data.get("text")

        if status == "not_in_source":
            return {"status": "not_in_source", "text": None, "error": None}
        if status == "corrected" and corrected:
            return {"status": "corrected", "text": str(corrected).strip(), "error": None}
        if corrected and status != "not_in_source":
            return {"status": "corrected", "text": str(corrected).strip(), "error": None}

        return {
            "status": "error",
            "text": None,
            "error": "Gemini returned unparseable or empty correction JSON",
        }
    except Exception as exc:
        logger.exception("Gemini correction failed (%s): %s", type(exc).__name__, exc)
        return {
            "status": "error",
            "text": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def rewrite_hallucination(sentence: str, source_chunk: str) -> str:
    """Backward-compatible wrapper (single chunk). Prefer correct_claim."""
    out = correct_claim(sentence, [source_chunk] if source_chunk else [])
    if out["status"] == "corrected" and out.get("text"):
        return out["text"]
    if out["status"] == "not_in_source":
        return "[NOT IN SOURCE]"
    return "[NOT IN SOURCE]"
