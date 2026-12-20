"""Split LLM output into claim sentences using spaCy."""
import re
from typing import List

import spacy

nlp = spacy.load("en_core_web_sm")


def _keep_short_factual(cleaned: str) -> bool:
    words = cleaned.split()
    if len(words) >= 5:
        return True
    if any(ch.isdigit() for ch in cleaned):
        return True
    for i, word in enumerate(words):
        if i == 0:
            continue
        if re.match(r"^[A-Z][a-z]+", word):
            return True
    return False


def split_into_sentences(text: str, keep_short_factual: bool = False) -> List[str]:
    """Split text into sentences, filter short ones, normalize whitespace."""
    if not text or not text.strip():
        return []

    normalized = " ".join(text.replace("\n", " ").split())
    doc = nlp(normalized)
    sentences: List[str] = []

    for sent in doc.sents:
        cleaned = " ".join(sent.text.split())
        if keep_short_factual:
            if _keep_short_factual(cleaned):
                sentences.append(cleaned)
        elif len(cleaned.split()) >= 5:
            sentences.append(cleaned)

    return sentences
