# Part 2b — BERT extractive summarizer (inference side)
#
# Scores each sentence of the uploaded paper with a BERT classifier
# fine-tuned by train_bert_summarizer.py, then keeps the top-scoring
# sentences (restored to their original reading order) as a draft summary.
# generate.py's polish chain rewrites that draft into fluent prose — this
# module never talks to Llama itself.
import os
import re

import torch
from transformers import BertForSequenceClassification, BertTokenizerFast

from verify import split_sentences

CHECKPOINT_DIR = "models/bert_summarizer"
MAX_SEQ_LEN = 64

_model = None
_tokenizer = None


def _dedupe_near_duplicates(sentences: list[str]) -> list[str]:
    """ingest.py's chunks overlap by 200 chars, so a span of raw text can
    appear twice across adjacent chunks — but an abbreviation-like period
    (e.g. "VII.") can make the sentence splitter cut the two copies at
    different points, so they aren't byte-identical even though they're
    the same underlying sentence (confirmed live: one copy truncated at
    "...optimizing VII." right where the other continues to "...for space
    surveillance."). Fingerprint by a normalized prefix instead of the
    whole string, keeping whichever copy is longest (most complete)."""
    FINGERPRINT_LEN = 50
    best_for_fingerprint: dict[str, str] = {}
    order: list[str] = []
    for s in sentences:
        fingerprint = re.sub(r"\s+", " ", s[:FINGERPRINT_LEN]).strip()
        if fingerprint not in best_for_fingerprint:
            best_for_fingerprint[fingerprint] = s
            order.append(fingerprint)
        elif len(s) > len(best_for_fingerprint[fingerprint]):
            best_for_fingerprint[fingerprint] = s
    return [best_for_fingerprint[fp] for fp in order]


class SummarizerNotTrainedError(Exception):
    """Raised when models/bert_summarizer/ doesn't exist yet — run
    `python train_bert_summarizer.py` once to produce it before this module
    can score anything."""


def get_model_and_tokenizer():
    global _model, _tokenizer
    if _model is None:
        if not os.path.isdir(CHECKPOINT_DIR):
            raise SummarizerNotTrainedError(
                f"No checkpoint at {CHECKPOINT_DIR}/ — run "
                "`python train_bert_summarizer.py` first."
            )
        _tokenizer = BertTokenizerFast.from_pretrained(CHECKPOINT_DIR)
        _model = BertForSequenceClassification.from_pretrained(CHECKPOINT_DIR)
        _model.eval()
    return _model, _tokenizer


def score_sentences(sentences: list[str]) -> list[float]:
    """Salience score per sentence (higher = more likely to belong in a
    summary). Sentences are scored independently of each other — no joint
    document-level encoding — see train_bert_summarizer.py's module comment
    for why that trade-off was made to keep training tractable on CPU."""
    if not sentences:
        return []
    model, tokenizer = get_model_and_tokenizer()
    encodings = tokenizer(
        sentences,
        truncation=True,
        padding=True,
        max_length=MAX_SEQ_LEN,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**encodings).logits.squeeze(-1)
    return logits.tolist()


def summarize(chunks, max_sentences: int = 6) -> str:
    """List of LangChain Documents (see ingest.load_and_chunk) -> a draft
    extractive summary: the highest-scoring sentences from the whole paper,
    restored to their original reading order."""
    full_text = "\n".join(chunk.page_content for chunk in chunks)
    sentences = _dedupe_near_duplicates(split_sentences(full_text))
    scores = score_sentences(sentences)

    top_indices = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
    top_indices = sorted(top_indices[:max_sentences])
    return " ".join(sentences[i] for i in top_indices)


if __name__ == "__main__":
    from ingest import load_and_chunk

    chunks = load_and_chunk("data/paper.pdf")
    draft = summarize(chunks, max_sentences=6)

    print(f"draft extractive summary ({len(draft.split())} words):\n\n{draft}\n")

    assert draft, "expected a non-empty draft summary"
    print("sanity check passed: draft summary is non-empty")
