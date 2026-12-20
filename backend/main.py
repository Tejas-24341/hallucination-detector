"""FastAPI server for hallucination detection and grounding."""
import json
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config import PipelineConfig
from pdf_ingester import extract_text_from_pdf
from pipeline import run_pipeline, run_pipeline_streaming
from rewriter import gemini_configured, gemini_model_name

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

app = FastAPI(title="Hallucination Detector", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SourceDocument(BaseModel):
    label: str
    text: str


class PipelineConfigRequest(BaseModel):
    nli_pooling: Optional[str] = None
    risk_mode: Optional[str] = None
    verify_requires_grounded: Optional[bool] = None
    keep_short_factual: Optional[bool] = None
    nli_temperature: Optional[float] = None
    nli_tau_entail: Optional[float] = None
    nli_tau_contradict: Optional[float] = None


class AnalyzeRequest(BaseModel):
    llm_output: str
    source_text: str
    source_documents: Optional[List[SourceDocument]] = None
    stream: bool = True
    rewrite: bool = True
    config: Optional[PipelineConfigRequest] = None


def _serialize_source_documents(source_documents: Optional[List[SourceDocument]]):
    if not source_documents:
        return None
    return [{"label": doc.label, "text": doc.text} for doc in source_documents]


def _parse_form_bool(value: str, default: bool = True) -> bool:
    if value is None:
        return default
    return value.lower() in ("true", "1", "yes")


def _resolve_config(override: Optional[PipelineConfigRequest]) -> PipelineConfig:
    base = PipelineConfig.from_env()
    if not override:
        return base
    return base.merge_override(override.model_dump(exclude_none=True))


def _pipeline_response(result: dict, include_source_text: bool = False) -> dict:
    payload = {
        "sentences": result["sentences"],
        "overall_trust_score": result["overall_trust_score"],
        "original_trust_score": result["original_trust_score"],
        "corrected_output": result.get("corrected_output", ""),
        "removed_count": result.get("removed_count", 0),
        "hallucinated_count": result["hallucinated_count"],
        "grounded_count": result["grounded_count"],
        "unsupported_count": result.get("unsupported_count", 0),
        "total": result["total"],
        "config_used": result.get("config_used", PipelineConfig.from_env().to_public_dict()),
        "settings_used": result.get("settings_used", {}),
    }
    if include_source_text:
        payload["source_text"] = result.get("source_text", "")
    return payload


def _ndjson_stream(
    llm_output: str,
    source_text: str,
    source_documents: Optional[List[SourceDocument]] = None,
    rewrite: bool = True,
    config: Optional[PipelineConfig] = None,
):
    docs = _serialize_source_documents(source_documents)
    for item in run_pipeline_streaming(
        llm_output, source_text, docs, rewrite=rewrite, config=config
    ):
        yield json.dumps(item) + "\n"


@app.post("/analyze")
async def analyze(request: AnalyzeRequest):
    """Analyze LLM output against source text. Streams NDJSON by default."""
    docs = _serialize_source_documents(request.source_documents)
    config = _resolve_config(request.config)

    if request.stream:
        return StreamingResponse(
            _ndjson_stream(
                request.llm_output,
                request.source_text,
                request.source_documents,
                rewrite=request.rewrite,
                config=config,
            ),
            media_type="application/x-ndjson",
        )

    result = await run_in_threadpool(
        run_pipeline,
        request.llm_output,
        request.source_text,
        docs,
        request.rewrite,
        config,
    )
    return _pipeline_response(result)


@app.post("/extract-pdf")
async def extract_pdf(pdf_file: UploadFile = File(...)):
    """Extract plain text from a PDF file."""
    file_bytes = await pdf_file.read()
    text = extract_text_from_pdf(file_bytes)
    return {
        "text": text,
        "filename": pdf_file.filename or "document.pdf",
    }


@app.post("/analyze-pdf")
async def analyze_pdf(
    pdf_file: UploadFile = File(...),
    llm_output: str = Form(...),
    stream: str = Form(default="true"),
    rewrite: str = Form(default="true"),
):
    """Extract PDF text and analyze LLM output against it."""
    file_bytes = await pdf_file.read()
    source_text = extract_text_from_pdf(file_bytes)
    label = pdf_file.filename or "Uploaded PDF"
    source_documents = [{"label": label, "text": source_text}]
    use_stream = _parse_form_bool(stream, default=True)
    use_rewrite = _parse_form_bool(rewrite, default=True)
    config = _resolve_config(None)

    docs = [SourceDocument(label=label, text=source_text)]

    if use_stream:
        return StreamingResponse(
            _ndjson_stream(llm_output, source_text, docs, rewrite=use_rewrite, config=config),
            media_type="application/x-ndjson",
        )

    result = await run_in_threadpool(
        run_pipeline,
        llm_output,
        source_text,
        _serialize_source_documents(docs),
        use_rewrite,
        config,
    )
    result["source_text"] = source_text
    return _pipeline_response(result, include_source_text=True)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "gemini_configured": gemini_configured(),
        "gemini_model": gemini_model_name(),
    }
