"""Natural language inference for claim vs source grounding."""

import os

from typing import Dict, Optional



from transformers import AutoModelForSequenceClassification, AutoTokenizer

import torch



_MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

_tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)

_model = AutoModelForSequenceClassification.from_pretrained(_MODEL_NAME)

_model.eval()



# confidence is softmax(logits / temperature)[argmax label index], not a correctness guarantee.

_NLI_TEMPERATURE = float(os.getenv("NLI_TEMPERATURE", "1.0"))





def _build_id2label():

    mapping = {}

    for idx, name in _model.config.id2label.items():

        mapping[int(idx)] = name.upper()

    return mapping





_ID2LABEL = _build_id2label()

_VERDICT_MAP = {

    "ENTAILMENT": "GROUNDED",

    "CONTRADICTION": "HALLUCINATED",

    "NEUTRAL": "UNSUPPORTED",

}





def _extract_probabilities(probs) -> Dict[str, float]:

    out = {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.0}

    for idx, name in _model.config.id2label.items():

        key = name.lower()

        if key in out:

            out[key] = float(probs[int(idx)].item())

    return out





def _label_from_thresholds(probs: Dict[str, float], tau_entail: float, tau_contradict: float) -> str:

    if probs["entailment"] >= tau_entail:

        return "ENTAILMENT"

    if probs["contradiction"] >= tau_contradict:

        return "CONTRADICTION"

    return "NEUTRAL"





def classify(

    sentence: str,

    source_chunk: str,

    *,

    temperature: Optional[float] = None,

    tau_entail: Optional[float] = None,

    tau_contradict: Optional[float] = None,

) -> Dict:

    """

    Classify whether sentence is entailed by source chunk.

    confidence is softmax(logits / temperature)[argmax] for the chosen label.

    Returns label, verdict, confidence, probabilities, probs (alias).

    """

    temp = _NLI_TEMPERATURE if temperature is None else temperature

    if temp <= 0:

        temp = 1.0



    inputs = _tokenizer(

        source_chunk,

        sentence,

        return_tensors="pt",

        truncation=True,

        max_length=512,

    )



    with torch.no_grad():

        logits = _model(**inputs).logits[0]

        scaled = logits / temp

        probs_t = torch.softmax(scaled, dim=-1)

        probabilities = _extract_probabilities(probs_t)



        if tau_entail is not None or tau_contradict is not None:
            label = _label_from_thresholds(
                probabilities,
                tau_entail if tau_entail is not None else 1.1,
                tau_contradict if tau_contradict is not None else 1.1,
            )

            label_idx = next(

                (int(i) for i, n in _model.config.id2label.items() if n.upper() == label),

                int(torch.argmax(probs_t).item()),

            )

        else:

            label_idx = int(torch.argmax(probs_t).item())

            label = _ID2LABEL.get(label_idx, "NEUTRAL")



        confidence = float(probs_t[int(torch.argmax(probs_t).item())].item())



    verdict = _VERDICT_MAP.get(label, "UNSUPPORTED")



    return {

        "label": label,

        "verdict": verdict,

        "confidence": confidence,

        "probabilities": probabilities,

        "probs": probabilities,

    }
