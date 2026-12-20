# Source-Grounded Hallucination Detection and Correction

## Abstract

This project implements a sentence-level system for checking English LLM output against user-provided source material. A React application sends the answer and source to a FastAPI service. The service splits the answer into sentences, retrieves semantically similar source passages with MiniLM embeddings and FAISS, and classifies each claim–passage pair with a DeBERTa-v3 natural language inference (NLI) cross-encoder. It reports each sentence as **GROUNDED**, **HALLUCINATED** (contradicted), or **UNSUPPORTED** (not established by the retrieved evidence), along with evidence, risk, and trust-score information. An optional Gemini-backed correction loop proposes source-grounded rewrites and accepts them only after NLI validation.

The repository contains four small HaluEval-style examples and scripts for API evaluation and retrieval/risk ablations. It does not contain a completed metrics run, confusion matrix, ROC data, or a full HaluEval evaluation. Consequently, this report describes the implemented evaluation procedure but does not invent precision, recall, F1, AUROC, or comparative results.

## 1. Introduction

### 1.1 NLP and language-model context

Natural language processing (NLP) concerns computational methods for understanding and generating human language. Modern large language models (LLMs) use Transformer architectures to predict and generate text from context. Because generation is optimized for plausible continuations rather than guaranteed factual correctness, fluent output may contain unsupported or false claims.

### 1.2 Hallucination types

This project uses two useful categories:

- **Intrinsic hallucination:** a generated claim conflicts with the supplied source, such as changing a date, quantity, entity, or relationship.
- **Extrinsic hallucination:** a claim is absent from the supplied source. It may be false, true, or simply impossible to verify using that source.

The system labels direct contradictions as **HALLUCINATED** and claims without sufficient support as **UNSUPPORTED**. These labels are deliberately distinct: absence of evidence in the provided documents is not proof that a claim is false.

### 1.3 Objective and scope

The objective is to provide sentence-level, source-grounded claim verification and optional correction for English text. The system is intended to help a person inspect generated content; its scores and labels are not a substitute for expert review or external fact-checking. The verifier does not establish whether the source itself is accurate, and it cannot reliably assess claims that the source does not address.

## 2. NLP Topic Overview

### 2.1 Claim verification through NLI

Natural language inference asks whether a premise entails, contradicts, or is neutral toward a hypothesis. Here, a retrieved source passage is the premise and a sentence from the LLM answer is the hypothesis:

| NLI relationship | Application verdict | Interpretation |
|---|---|---|
| Entailment | `GROUNDED` | The passage supports the claim |
| Contradiction | `HALLUCINATED` | The passage conflicts with the claim |
| Neutral | `UNSUPPORTED` | The passage does not establish the claim |

The NLI model is a cross-encoder: it receives both texts together and predicts their relationship. This differs from retrieval embeddings, which encode each text separately to find semantically similar passages.

### 2.2 Potential use cases

Source-grounded verification can be useful in:

- **Retrieval-augmented generation (RAG) chatbots:** checking answer sentences against retrieved context.
- **Legal research support:** flagging statements that need source review; not determining legal correctness.
- **Medical information workflows:** highlighting claims not supported by supplied clinical material; not providing clinical validation.
- **Education:** helping learners compare generated explanations with assigned reading.

These are potential applications, not validated deployment settings for this project.

### 2.3 Challenges

Verification remains difficult when claims contain negation, numbers, dates, comparisons, or multiple propositions. A semantically similar passage can still fail to contain the decisive fact. Retrieval misses may therefore cause a supported claim to appear unsupported. Conversely, model errors can label a claim grounded or contradictory incorrectly. Claims requiring outside knowledge, ambiguous references, or context spread across multiple passages may also be unverifiable by the current pipeline.

## 3. Application and API

### 3.1 User workflow

The React application accepts pasted source text and generated output. A user may upload up to three PDFs; the backend extracts their text and returns it for use as source material. The user can select **Detection only (no rewrite)** or allow optional Gemini rewriting.

The interface consumes a newline-delimited JSON (NDJSON) stream. As each sentence is processed, it receives its verdict, risk, retrieved source passage, evidence sentence, source label, and correction status. A final summary event provides sentence counts, the corrected output, and the original and post-correction trust scores.

### 3.2 API endpoints

| Endpoint | Function |
|---|---|
| `POST /analyze` | Verify text against pasted source and optional labeled source documents |
| `POST /analyze-pdf` | Extract text from a PDF and verify against it |
| `POST /extract-pdf` | Extract PDF text without verification |
| `GET /health` | Report service health and Gemini configuration/model name |

`/analyze` accepts `llm_output`, `source_text`, optional `source_documents`, `stream`, `rewrite`, and optional per-request pipeline configuration. Streaming is enabled by default. Non-streaming analysis runs in a thread pool so that inference does not block the async request loop.

### 3.3 Limitations

The repository does not document measured throughput or a fixed API latency. End-to-end response time depends on model loading, input length, retrieval and NLI inference, and—when enabled—external Gemini requests. First use may be slower because model weights are downloaded. Gemini availability, quotas, network conditions, and provider rate limits may affect rewriting; detection-only mode avoids Gemini. PDF text extraction works on text-bearing PDFs and is not an OCR pipeline for scanned pages. The app is English-oriented and uses an English spaCy model.

## 4. Model and Architecture

### 4.1 Implemented architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│ React UI: source text / up to 3 PDFs + LLM answer; NDJSON rendering  │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ POST /analyze or /analyze-pdf
                                   ▼
┌────────────────────────────── FastAPI ────────────────────────────────┐
│ PDF extraction (optional)                                             │
│ LLM answer ── spaCy sentence splitting ── claim sentences             │
│ Source docs ── 200-word chunks, 50-word overlap                       │
│               ── MiniLM normalized embeddings ── FAISS inner product  │
│ For each claim: retrieve top 3 passages                               │
│               ── DeBERTa NLI cross-encoder ── verdict + probabilities │
│               ── risk score + evidence sentence                       │
│ Optional non-grounded claim ── Gemini correction (≤3 attempts)        │
│               ── NLI re-verification                                  │
│ Emit sentence events, then summary/trust scores                       │
└───────────────────────────────────────────────────────────────────────┘
```

### 4.2 Retrieval embeddings and cosine similarity

The retriever uses `sentence-transformers/all-MiniLM-L6-v2`. Source chunks and query claims are encoded separately and normalized. FAISS performs inner-product search; for unit-normalized vectors, inner product is cosine similarity:

\[
\operatorname{cos}(u,v)=\frac{u\cdot v}{\|u\|_2\|v\|_2}
\qquad\text{and, if }\|u\|_2=\|v\|_2=1,\quad \operatorname{cos}(u,v)=u\cdot v.
\]

The API returns up to three passages for each claim. The default `top1` setting applies NLI to the most similar passage. The optional `maxk` setting applies NLI to all retrieved passages and prefers a passage classified as entailment, then one classified as contradiction, otherwise the top-ranked passage.

### 4.3 NLI cross-encoder

The repository loads `cross-encoder/nli-deberta-v3-base`, a DeBERTa-v3 **base** NLI checkpoint. Although the project outline mentioned DeBERTa-v3-small, the configured model is the base variant; the report follows the implementation. The source passage and claim are tokenized as a pair, truncated to a maximum sequence length of 512 tokens, and passed jointly to the classifier.

Given class logits \(z_i\) and temperature \(T\), class probabilities are:

\[
p_i=\operatorname{softmax}(z/T)_i
=\frac{\exp(z_i/T)}{\sum_j\exp(z_j/T)}.
\]

The default NLI temperature is \(T=1.0\). Optional entailment and contradiction thresholds are configurable. A softmax probability is model confidence, not a calibrated probability that the verdict is correct.

### 4.4 Risk and trust scores

The default `v2` per-sentence risk score clips confidence \(c\) and retrieval similarity \(s\) to \([0,1]\), then applies:

\[
R_{\text{v2}}=
\begin{cases}
0.6+0.4c, & \text{contradiction}\\
0.35+0.30(1-s), & \text{neutral / unsupported}\\
0.5(1-c), & \text{entailment}
\end{cases}
\]

The earlier `original` mode is:

\[
R_{\text{original}}=
\begin{cases}
c(1-s), & \text{contradiction}\\
0.5(1-s), & \text{neutral / unsupported}\\
1-c, & \text{entailment}.
\end{cases}
\]

For \(n\) analyzed sentences, the trust score is:

\[
\operatorname{Trust}=1-\frac{1}{n}\sum_{i=1}^{n}R_i.
\]

An empty result has trust score 1.0 in the current implementation. `original_trust_score` uses risks before rewriting; `overall_trust_score` uses the final per-sentence risk state after any verified correction. The formulas are hand-designed heuristics, not empirically calibrated probabilities. In `maxk` mode, the selected NLI passage can differ from the highest-similarity passage, while the reported retrieval similarity is currently the top-ranked passage's similarity; this should be reconciled during risk-score revision.

## 5. Dataset and Preprocessing

### 5.1 Data actually present

The repository contains four local examples in `data/benchmark_examples.json`. They are described as HaluEval-style examples; they are not the full official HaluEval dataset. The four answer/source pairs contain two explicit contradictions, one unsupported claim, and one fully grounded answer. This is a smoke-test-sized benchmark, not a representative evaluation set.

| Example type in local data | Count |
|---|---:|
| Contradiction / expected hallucination | 2 |
| Unsupported / not in source | 1 |
| Grounded | 1 |
| Total pairs | 4 |

The evaluation script reduces notes to a binary target: notes containing “HALLUCINATED” or “CONTRADICT” are positive, and other notes are negative. At prediction time it treats only a `HALLUCINATED` sentence as positive, so `UNSUPPORTED` is folded into the negative class. This is a specific binary evaluation choice, not a claim that unsupported content is factually correct.

### 5.2 Cleaning, segmentation, and chunking

- **Sentence splitting:** `en_core_web_sm` segments the generated answer. By default, sentences with fewer than five whitespace-delimited words are dropped. The optional `keep_short_factual` setting retains short sentences containing digits or an internal capitalized word.
- **Source chunking:** source text is whitespace-split into chunks of 200 words, with 50 words of overlap (150-word stride).
- **PDF preprocessing:** PyMuPDF extracts text from pages, collapses whitespace, and joins non-empty page text.
- **Embedding preparation:** MiniLM produces normalized vectors for all chunks; FAISS stores them in an inner-product index.
- **NLI preparation:** claim and source passage are tokenized jointly with truncation at 512 tokens.

Dropping short claims can omit exactly the terse factual statements (for example, dates or quantities) that a verifier should inspect. Word-based chunking can also split a supporting fact across chunk boundaries.

## 6. Implementation

### 6.1 Main libraries

| Area | Implemented technologies |
|---|---|
| API | FastAPI, Uvicorn, Pydantic |
| Web UI | React 18, Vite, Tailwind CSS |
| Sentence processing | spaCy 3.7 with `en_core_web_sm` |
| Embeddings and retrieval | Sentence-Transformers, `all-MiniLM-L6-v2`, FAISS CPU, NumPy |
| NLI | Transformers, PyTorch, `cross-encoder/nli-deberta-v3-base` |
| PDF | PyMuPDF |
| Rewriting | Google Generative AI Python SDK, Gemini configured by environment |
| Evaluation | Requests, scikit-learn, pandas, matplotlib (evaluation dependencies) |

### 6.2 Pipeline pseudocode

```text
split answer into sentences
chunk source documents (200 words, 50-word overlap)
embed chunks and build a FAISS index

for each answer sentence:
    retrieve up to 3 source chunks by cosine similarity
    apply NLI to top-1 chunk, or pool NLI results across top-k
    map entailment / contradiction / neutral to application verdict
    calculate sentence risk and find a representative evidence sentence

    if rewrite is enabled and verdict is not GROUNDED:
        request a source-only correction from Gemini (temperature 0.1)
        repeat up to 3 iterations if the candidate is empty or unsupported
        accept only a candidate NLI-verified as GROUNDED
        otherwise mark it not-in-source or an explicit correction error

stream sentence results and a final summary
aggregate original and final risks into trust scores
```

### 6.3 Configured parameters

| Parameter | Implemented default / behavior |
|---|---|
| Retrieval count | Top 3 chunks |
| Chunk length / overlap | 200 / 50 words |
| NLI pooling | `top1` by default; optional `maxk` |
| Risk mode | `v2` by default; optional `original` |
| NLI temperature | 1.0 |
| NLI pair maximum length | 512 tokens |
| Short-sentence filter | Drop under 5 words by default |
| Correction attempts | Maximum 3 |
| Gemini generation temperature | 0.1 |
| Gemini output | JSON correction response requested |
| Rewrite validation | Each correction must be NLI-grounded against a provided passage |

The Gemini maximum output token count is not set by the correction code. A 512-token generation limit was not found in the implementation and should not be reported as configured.

## 7. Results and Evaluation

### 7.1 What has and has not been measured

The evaluation script posts examples to a running `/analyze` API with rewriting disabled and writes Precision, Recall, F1, AUROC, Accuracy, sample count, and seed to a CSV. It defaults to \(n=20\), but the bundled benchmark has only four examples, so at most four can be selected. No `results/` metrics artifacts are present in the repository snapshot, and no full HaluEval run is documented.

Therefore no defensible numerical test metrics can be reported from the available project files:

| Variant | Precision | Recall | F1 | AUROC |
|---|---:|---:|---:|---:|
| Baseline NLI / API | Not measured | Not measured | Not measured | Not measured |
| Pipeline, top-1 retrieval | Not measured | Not measured | Not measured | Not measured |
| Pipeline, max-k pooling | Not measured | Not measured | Not measured | Not measured |
| Pipeline with rewriting | Not measured | Not measured | Not measured | Not measured |
| Pipeline without rewriting | Not measured | Not measured | Not measured | Not measured |

The ablation runner does define baseline, top-1/max-k, and original/v2 risk variants, but its evaluation requests set `rewrite` to false. Thus it does not provide the requested with-rewrite versus without-rewrite comparison. It also does not define a separate plain-NLI baseline that bypasses retrieval and risk scoring.

### 7.2 Confusion matrix and ROC

The evaluation script produces aggregate scores only; it does not save per-example predictions or confusion-matrix cells, and the repository has no ROC curve artifact. Those plots and counts cannot be reconstructed without running evaluation and retaining its predictions.

| Actual \ Predicted | Grounded / non-hallucinated | Hallucinated |
|---|---:|---:|
| Non-hallucinated (grounded + unsupported under script's binary mapping) | Not measured | Not measured |
| Hallucinated / contradiction | Not measured | Not measured |

| ROC quantity | Value |
|---|---|
| False-positive-rate / true-positive-rate points | Not recorded |
| AUROC | Not measured |

### 7.3 Error analysis and comparison plan

The four bundled examples cover a few basic cases—two explicit contradictions, one source-absent claim, and one grounded answer—but they do not support meaningful statistical error analysis. The script's binary conversion additionally merges unsupported and grounded cases on the negative side. Future evaluation should preserve the three-way labels and report a 3×3 confusion matrix as well as a clearly defined binary task.

For a valid comparison:

1. Evaluate a plain NLI baseline on a fixed passage selection.
2. Evaluate the full retrieval-plus-NLI pipeline with top-1 and max-k pooling, using identical examples and seeds.
3. Compare detection-only with rewriting on the same inputs, keeping original verdicts separate from post-correction outcomes.
4. Save per-example labels, scores, and decisions to calculate confusion matrices, ROC curves, and confidence intervals.
5. Run on a documented, sufficiently large benchmark split. If using official HaluEval, state its task subset, sample count, filtering, and label mapping.

## 8. Discussion

### 8.1 Strengths

The system gives sentence-level explanations instead of a single opaque answer-level judgment. It exposes retrieved evidence and distinguishes contradiction from lack of support. Top-k retrieval and optional pooling can find supporting passages that are not the nearest single chunk. Original scores are retained independently of rewriting, and unverified proposed corrections are not accepted as grounded. Streaming makes intermediate results available before the full analysis completes.

### 8.2 Weaknesses and sources of error

Retrieval recall is a prerequisite for reliable verification. If the relevant fact is absent from the top three chunks, NLI sees incomplete evidence. The cross-encoder sees at most 512 pair tokens, and a chunk may be truncated. Sentence-level splitting can discard short claims or fail to isolate atomic propositions. A sentence combining true and false subclaims may receive one coarse verdict. NLI models can also be sensitive to negation, numerals, entity aliases, and domain shift.

The risk score is heuristic and uses different dependencies by verdict class: retrieval similarity affects the neutral branch directly, but not the v2 contradiction or entailment branches. It should not be interpreted as calibrated factuality. Further, in max-k mode the NLI-selected passage and score-driving top-1 similarity may refer to different passages. Mean aggregation gives each sentence equal weight, regardless of importance or number of claims.

Rewriting introduces additional latency and external-service dependencies. NLI validation reduces—but does not eliminate—the chance that a rewrite is wrong. A claim not covered by the supplied source may be removed even if it is true in the wider world. Provider quotas and network errors can leave correction unavailable; the UI also depends on backend connectivity.

### 8.3 Impact of retrieval and preprocessing

Overlapping source chunks can preserve some context across boundaries, but the overlap does not guarantee that every claim's full context fits within one chunk. Increasing retrieval coverage may improve recall at increased model cost. Retaining all factual short sentences and decomposing compound sentences into atomic claims are important preprocessing improvements. They should be evaluated on a labeled benchmark rather than assumed to improve performance.

### 8.4 Value of the app and API

The React interface packages text input, PDF extraction, streaming annotations, evidence display, and trust summaries into a usable workflow. FastAPI makes verification available to other clients, supports both streamed and non-streamed responses, accepts multiple labeled source documents, and exposes configuration overrides for experiments. These features improve inspection and integration; they do not themselves establish model accuracy.

## 9. Conclusion and Future Work

This project demonstrates an end-to-end source-grounded verification workflow: sentence segmentation, semantic evidence retrieval, NLI classification, risk/trust aggregation, optional correction, and a streaming web interface. A key design distinction is that contradiction and lack of source support are different outcomes. The principal lesson is that the quality of a verification verdict depends jointly on claim segmentation, retrieval coverage, NLI behavior, and the reliability of the supplied evidence.

The current repository does not establish benchmark performance. Its local four-example dataset is useful for smoke testing, but saved metric runs and a broader labeled evaluation are needed before making accuracy claims or presenting a baseline comparison.

Priority future work:

1. **Revise and calibrate the risk formula.** Align similarity with the exact passage used for NLI, define behavior for missing evidence, and calibrate scores on held-out labeled data. Report calibration and classification metrics separately.
2. **Use all retrieved evidence consistently.** Evaluate NLI pooling across all three chunks, rather than only top-1 by default, with matched latency and accuracy measurements.
3. **Extract atomic claims.** Split compound sentences into atomic propositions and evaluate numbers, dates, negation, and entity relations explicitly.
4. **Improve preprocessing.** Avoid dropping short factual claims; preserve document structure, page/paragraph context, and source references where possible.
5. **Expand evaluation.** Run a documented HaluEval subset and relevant source-grounding benchmarks such as FEVER; preserve three-way labels and save predictions for error analysis, confusion matrices, and ROC curves.
6. **Compare correction fairly.** Measure detection-only and rewrite-enabled modes on the same examples, report original detection separately from correction success, and include latency and external API failure rates.
7. **Extend language and domain coverage.** Add multilingual sentence splitting, retrieval models, and NLI models, with separate evaluation for each language and high-stakes domain.

## 10. References

1. Vaswani, A. et al. (2017). “Attention Is All You Need.” *Advances in Neural Information Processing Systems (NeurIPS)*. https://arxiv.org/abs/1706.03762
2. Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.” *NAACL-HLT*. https://doi.org/10.18653/v1/N19-1423
3. He, P. et al. (2021). “DeBERTa: Decoding-enhanced BERT with Disentangled Attention.” *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/2006.03654
4. Williams, A., Nangia, N., and Bowman, S. R. (2018). “A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference.” *NAACL-HLT*. https://doi.org/10.18653/v1/N18-1101
5. Li, J. et al. (2023). “HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models.” *EMNLP*. https://aclanthology.org/2023.emnlp-main.397/
6. Thorne, J. et al. (2018). “FEVER: a Large-scale Dataset for Fact Extraction and VERification.” *NAACL-HLT*. https://doi.org/10.18653/v1/N18-1074
7. Lewis, P. et al. (2020). “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.” *NeurIPS*. https://arxiv.org/abs/2005.11401
8. Reimers, N. and Gurevych, I. (2019). “Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.” *EMNLP-IJCNLP*. https://doi.org/10.18653/v1/D19-1410
9. Johnson, J., Douze, M., and Jégou, H. (2019). “Billion-scale similarity search with GPUs.” *IEEE Transactions on Big Data*. https://doi.org/10.1109/TBDATA.2019.2921572
10. Manakul, P., Liusie, A., and Gales, M. J. F. (2023). “SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models.” *EMNLP*. https://aclanthology.org/2023.emnlp-main.557/

### Project implementation references

- [`backend/pipeline.py`](./backend/pipeline.py): end-to-end pipeline, streaming events, verdict aggregation, risk/trust aggregation.
- [`backend/retriever.py`](./backend/retriever.py): chunking, MiniLM embeddings, FAISS retrieval.
- [`backend/nli_classifier.py`](./backend/nli_classifier.py): DeBERTa NLI model, softmax, labels, thresholds.
- [`backend/hallucination_scorer.py`](./backend/hallucination_scorer.py): risk-score formulas.
- [`backend/rewriter.py`](./backend/rewriter.py) and [`backend/correction.py`](./backend/correction.py): Gemini correction and NLI validation.
- [`backend/sentence_splitter.py`](./backend/sentence_splitter.py): English sentence segmentation and short-sentence filtering.
- [`backend/main.py`](./backend/main.py): FastAPI endpoints and request/response behavior.
- [`data/benchmark_examples.json`](./data/benchmark_examples.json): four local benchmark examples.
- [`eval/evaluate_api.py`](./eval/evaluate_api.py) and [`eval/run_ablation.ps1`](./eval/run_ablation.ps1): evaluation metrics and configured ablation variants.
