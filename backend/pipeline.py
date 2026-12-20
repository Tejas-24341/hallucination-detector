"""End-to-end hallucination detection and grounding pipeline."""

from typing import Any, Dict, Generator, List, Optional, Tuple



from config import PipelineConfig

from correction import attempt_correction

from evidence import best_evidence_sentence, evidence_relation_from_verdict

from hallucination_scorer import compute_risk_score

from nli_classifier import classify

from retriever import ChunkTuple, build_index, chunk_document, chunk_labeled_documents, retrieve_top_k

from sentence_splitter import split_into_sentences



RetrievalHit = Tuple[str, float, str]

NOT_IN_SOURCE = "[NOT IN SOURCE]"





def _prepare_chunk_tuples(

    source_text: str,

    source_documents: Optional[List[Dict]] = None,

) -> List[ChunkTuple]:

    """Build labeled chunk tuples from optional multi-document input."""

    if source_documents:

        docs = [(doc.get("text", ""), doc.get("label", "Pasted source")) for doc in source_documents]

        docs = [(text, label) for text, label in docs if text and text.strip()]

        if docs:

            return chunk_labeled_documents(docs)

    return [(chunk, "Pasted source") for chunk in chunk_document(source_text)]





def _classify(sentence: str, chunk: str, cfg: PipelineConfig) -> Dict:

    return classify(sentence, chunk if chunk else " ", **cfg.classify_kwargs())





def _nli_from_retrieved(

    sentence: str,

    retrieved: List[RetrievalHit],

    pooling: str,

    cfg: PipelineConfig,

) -> Tuple[Dict, str, float, str]:

    """Run NLI (top1 or maxk) and return result + evidence chunk metadata."""

    if not retrieved:

        empty = _classify(sentence, " ", cfg)

        return empty, "", 0.0, "Pasted source"



    if pooling != "maxk":

        source_chunk, retrieval_score, source_label = retrieved[0]

        nli_result = _classify(sentence, source_chunk, cfg)

        return nli_result, source_chunk, retrieval_score, source_label



    chunk_results = []

    for source_chunk, retrieval_score, source_label in retrieved:

        nli_result = _classify(sentence, source_chunk, cfg)

        chunk_results.append(

            {

                "source_chunk": source_chunk,

                "retrieval_score": retrieval_score,

                "source_label": source_label,

                "nli": nli_result,

            }

        )



    best_ent = max(chunk_results, key=lambda c: c["nli"]["probabilities"]["entailment"])

    best_con = max(chunk_results, key=lambda c: c["nli"]["probabilities"]["contradiction"])



    top1 = chunk_results[0]

    if best_ent["nli"]["label"] == "ENTAILMENT":

        pick = best_ent

        verdict = "GROUNDED"

        label = "ENTAILMENT"

    elif best_con["nli"]["label"] == "CONTRADICTION":

        pick = best_con

        verdict = "HALLUCINATED"

        label = "CONTRADICTION"

    else:

        pick = top1

        verdict = pick["nli"]["verdict"]

        label = pick["nli"]["label"]



    nli_result = {

        **pick["nli"],

        "label": label,

        "verdict": verdict,

    }

    return (

        nli_result,

        pick["source_chunk"],

        pick["retrieval_score"],

        pick["source_label"],

    )





def _build_corrected_output(sentences: List[Dict]) -> str:

    parts: List[str] = []

    for item in sentences:

        status = item.get("correction_status", "not_needed")

        if status in ("removed_not_in_source", "error"):
            continue
        if status == "corrected":
            if item.get("corrected_text"):
                parts.append(item["corrected_text"])
        else:
            parts.append(item["text"])

    return " ".join(parts)





def _settings_used(cfg: PipelineConfig, rewrite: bool) -> Dict[str, Any]:
    return {
        "risk_mode": cfg.risk_mode,
        "nli_pooling": cfg.nli_pooling,
        "rewrite": rewrite,
        "nli_temperature": cfg.nli_temperature,
        "thresholds": {
            "entailment": cfg.nli_tau_entail,
            "contradiction": cfg.nli_tau_contradict,
        },
        "nli_tau_entail": cfg.nli_tau_entail,
        "nli_tau_contradict": cfg.nli_tau_contradict,
    }





def _process_sentence(

    sentence: str,

    index,

    chunk_tuples: List[ChunkTuple],

    rewrite: bool = True,

    config: Optional[PipelineConfig] = None,

) -> Dict:

    """Analyze a single sentence through retrieval, NLI, scoring, and correction."""

    cfg = config or PipelineConfig.from_env()

    retrieved = retrieve_top_k(sentence, index, chunk_tuples, k=3)

    evidence_chunks = [hit[0] for hit in retrieved]



    nli_result, source_chunk, retrieval_score, source_label = _nli_from_retrieved(
        sentence, retrieved, cfg.nli_pooling, cfg
    )
    retrieval_similarity = retrieved[0][1] if retrieved else 0.0

    nli_label = nli_result["label"]

    verdict = nli_result["verdict"]

    confidence = nli_result["confidence"]

    nli_probs = nli_result.get("probs") or nli_result.get("probabilities", {})



    risk_score = compute_risk_score(
        nli_label, confidence, retrieval_similarity, mode=cfg.risk_mode

    )

    original_verdict = verdict

    original_risk_score = risk_score



    evidence_rel = evidence_relation_from_verdict(original_verdict)

    evidence_sent = best_evidence_sentence(sentence, source_chunk) if source_chunk else ""



    rewritten: Optional[str] = None

    final_text = sentence

    correction_status = "not_needed"

    corrected_text: Optional[str] = None

    correction_error: Optional[str] = None



    if original_verdict == "GROUNDED":

        correction_status = "not_needed"

    elif not rewrite:

        correction_status = "detection_only"

        final_text = sentence

    else:

        fix = attempt_correction(
            sentence,
            evidence_chunks,
            max_iterations=3,
            original_was_grounded=False,
            classify_fn=lambda claim, chunk: _classify(claim, chunk, cfg),
        )
        correction_status = fix["correction_status"]
        corrected_text = fix.get("corrected_text")
        correction_error = fix.get("correction_error")

        if correction_status == "corrected" and corrected_text:
            nli_after = fix.get("nli_result")
            if nli_after is None:
                nli_after = _classify(
                    corrected_text,
                    source_chunk or (evidence_chunks[0] if evidence_chunks else " "),
                    cfg,
                )
            if nli_after["verdict"] == "GROUNDED":
                final_text = corrected_text
                rewritten = corrected_text
                verdict = nli_after["verdict"]
                nli_label = nli_after["label"]
                confidence = nli_after["confidence"]
                nli_probs = nli_after.get("probs") or nli_after.get("probabilities", {})
                risk_score = compute_risk_score(
                    nli_label,
                    confidence,
                    retrieval_similarity,
                    mode=cfg.risk_mode,
                )
            else:
                correction_status = "removed_not_in_source"
                corrected_text = None
                final_text = NOT_IN_SOURCE
                rewritten = NOT_IN_SOURCE
                verdict = original_verdict
        elif correction_status in ("removed_not_in_source", "error"):
            verdict = original_verdict
            final_text = NOT_IN_SOURCE
            rewritten = NOT_IN_SOURCE
        else:
            correction_status = "error"
            corrected_text = None
            correction_error = correction_error or "Correction did not return a verified sentence"
            verdict = original_verdict
            final_text = NOT_IN_SOURCE
            rewritten = NOT_IN_SOURCE



    return {

        "text": sentence,

        "verdict": verdict,

        "original_verdict": original_verdict,

        "confidence": round(confidence, 4),

        "nli_probs": nli_probs,

        "risk_score": round(risk_score, 4),

        "original_risk_score": round(original_risk_score, 4),

        "source_chunk": source_chunk,

        "source_label": source_label,

        "evidence_relation": evidence_rel,

        "retrieval_similarity": round(retrieval_similarity, 4),

        "evidence_sentence": evidence_sent,

        "correction_status": correction_status,

        "corrected_text": corrected_text,

        "correction_error": correction_error,

        "rewritten": rewritten,

        "final_text": final_text,

    }





def _aggregate_trust(risk_scores: List[float]) -> float:

    if not risk_scores:

        return 1.0

    return round(max(0.0, 1.0 - (sum(risk_scores) / len(risk_scores))), 4)





def _summarize_results(results: List[Dict], cfg: PipelineConfig, rewrite: bool) -> Dict:

    grounded_count = 0

    hallucinated_count = 0

    unsupported_count = 0

    removed_count = 0



    for item in results:

        ov = item.get("original_verdict") or item.get("verdict")

        if ov == "GROUNDED":

            grounded_count += 1

        elif ov == "HALLUCINATED":

            hallucinated_count += 1

        else:

            unsupported_count += 1

        if item.get("correction_status") == "removed_not_in_source":

            removed_count += 1



    total = len(results)

    overall_trust_score = _aggregate_trust([item["risk_score"] for item in results])

    original_trust_score = _aggregate_trust([item["original_risk_score"] for item in results])



    return {

        "sentences": results,

        "overall_trust_score": overall_trust_score,

        "original_trust_score": original_trust_score,

        "corrected_output": _build_corrected_output(results),

        "removed_count": removed_count,

        "hallucinated_count": hallucinated_count,

        "grounded_count": grounded_count,

        "unsupported_count": unsupported_count,

        "total": total,

        "config_used": cfg.to_public_dict(),

        "settings_used": _settings_used(cfg, rewrite),

    }





def run_pipeline(

    llm_output: str,

    source_text: str,

    source_documents: Optional[List[Dict]] = None,

    rewrite: bool = True,

    config: Optional[PipelineConfig] = None,

) -> Dict:

    """Run full pipeline and return structured results."""

    cfg = config or PipelineConfig.from_env()

    sentences = split_into_sentences(llm_output, keep_short_factual=cfg.keep_short_factual)

    chunk_tuples = _prepare_chunk_tuples(source_text, source_documents)

    index = build_index(chunk_tuples)



    results: List[Dict] = []

    for sentence in sentences:

        results.append(_process_sentence(sentence, index, chunk_tuples, rewrite=rewrite, config=cfg))



    return _summarize_results(results, cfg, rewrite)





def run_pipeline_streaming(

    llm_output: str,

    source_text: str,

    source_documents: Optional[List[Dict]] = None,

    rewrite: bool = True,

    config: Optional[PipelineConfig] = None,

) -> Generator[Dict, None, None]:

    """Yield per-sentence results, then a final summary object."""

    cfg = config or PipelineConfig.from_env()

    sentences = split_into_sentences(llm_output, keep_short_factual=cfg.keep_short_factual)

    chunk_tuples = _prepare_chunk_tuples(source_text, source_documents)

    index = build_index(chunk_tuples)



    results: List[Dict] = []

    for index_num, sentence in enumerate(sentences):

        item = _process_sentence(sentence, index, chunk_tuples, rewrite=rewrite, config=cfg)

        item["index"] = index_num

        results.append(item)

        yield {"type": "sentence", **item}



    summary = _summarize_results(results, cfg, rewrite)

    yield {

        "type": "summary",

        "overall_trust_score": summary["overall_trust_score"],

        "original_trust_score": summary["original_trust_score"],

        "corrected_output": summary["corrected_output"],

        "removed_count": summary["removed_count"],

        "hallucinated_count": summary["hallucinated_count"],

        "grounded_count": summary["grounded_count"],

        "unsupported_count": summary["unsupported_count"],

        "total": summary["total"],

        "config_used": summary["config_used"],

        "settings_used": summary["settings_used"],

    }
