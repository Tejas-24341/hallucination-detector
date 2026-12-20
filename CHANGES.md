# Changes

## Response fields

- `corrected_output` (added): verified corrections and unchanged grounded sentences joined in original order. Sentences marked `removed_not_in_source` or `error` are omitted.
- `removed_count` (added): count of sentences with correction status `removed_not_in_source`.
- `settings_used` (added/expanded): includes `risk_mode`, `nli_pooling`, `rewrite`, `nli_temperature`, and configured NLI thresholds.

## Per-sentence fields

- `correction_status` (added): `not_needed`, `detection_only`, `corrected`, `removed_not_in_source`, or `error`.
- `corrected_text` (added): NLI-verified correction, otherwise `null`.
- `correction_error` (added): visible error detail for failed corrections, otherwise `null`.
- `evidence_relation` (added): relation from the original verdict (`supports`, `contradicts`, or `not_mentioned`).
- `retrieval_similarity` (added): cosine similarity for the top retrieved chunk.
- `evidence_sentence` (added): the most claim-similar sentence from the selected evidence chunk.
- `nli_probs` (added): NLI probability values for `entailment`, `neutral`, and `contradiction`.
- `final_text` (behavior clarified): grounded and detection-only sentences remain unchanged; corrected sentences use only NLI-verified text; removed sentences use `[NOT IN SOURCE]`; failed corrections do not fall back to the false original claim.
- `rewritten` (behavior clarified): retained for compatibility and contains only verified corrected text or the `[NOT IN SOURCE]` marker.
- `confidence` (behavior clarified): the selected class probability from temperature-scaled softmax logits. It is NLI model confidence, not a guarantee of correctness.
- `risk_score` / `original_risk_score` (behavior changed): default risk mode is now `v2`; `original_risk_score` is computed before any correction and does not depend on Gemini or rewrite mode.

## Other API and UI behavior

- `GET /health` reports `status`, `gemini_configured`, and `gemini_model`.
- `settings_used` is also present in the NDJSON summary event.
- Pasted source evidence uses the label `Pasted source`; uploaded PDFs retain their filename.
- The UI displays the backend's original trust score and separately displays the post-correction score. It no longer exposes a local sensitivity control.
- Detection-only mode does not attempt correction and hides the corrected-version panel. Correction errors are displayed rather than silently replaced with the original claim.
- Evidence is described as supporting, contradicting, or not mentioning a claim, with a full-passage expander.

Existing response fields remain available for backward compatibility.
