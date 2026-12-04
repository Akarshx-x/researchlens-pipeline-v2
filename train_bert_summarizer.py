# Part 2a — Fine-tune BERT for extractive summarization (training side)
#
# Run once, locally: `python train_bert_summarizer.py`. Produces the
# checkpoint bert_summarizer.py loads at inference time. Not part of the
# Streamlit app's runtime — needs requirements-train.txt installed
# separately (datasets, rouge-score), kept out of requirements.txt so the
# deployed app's dependency footprint doesn't grow.
#
# Scoped for CPU-only local training:
# - a small streamed subset of documents, not the full dataset
# - sentences capped per document (scientific papers run long)
# - a per-sentence classifier: BERT encodes each candidate sentence
#   independently, rather than a joint document-level encoder (the
#   BERTSUM-paper approach). The joint version is more accurate but far
#   more expensive to train without a GPU — this is the CPU-tractable
#   trade-off, still "BERT fine-tuned to pick summary sentences".
import itertools

from datasets import load_dataset
from rouge_score import rouge_scorer
from transformers import (
    BertForSequenceClassification,
    BertTokenizerFast,
    Trainer,
    TrainingArguments,
)
import torch

from bert_summarizer import CHECKPOINT_DIR, MAX_SEQ_LEN, get_model_and_tokenizer
from verify import split_sentences

BASE_MODEL = "bert-base-uncased"
# Mixed biomedical (PubMed) + CS/engineering (arXiv) sources — a model
# trained on PubMed alone learned "what a PubMed paper's important
# sentences look like" and misfired on a non-biomedical test paper
# (confirmed live: it picked author-bio sentences instead of paper
# content). Mixing domains is what ResearchLens actually needs, since it
# has to summarize research papers in general, not just one field.
DATASET_NAMES = ["ccdv/pubmed-summarization", "ccdv/arxiv-summarization"]

# Kept deliberately small for CPU-only local training — raise these if you
# move training to a GPU. Split evenly across DATASET_NAMES.
TRAIN_DOCS = 400
VAL_DOCS = 50
MAX_SENTENCES_PER_DOC = 40
ORACLE_SENTENCES = 3  # sentences the greedy oracle picks as "positive" per doc

_scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2"], use_stemmer=True)


def _rouge_avg(summary: str, reference: str) -> float:
    scores = _scorer.score(reference, summary)
    return (scores["rouge1"].fmeasure + scores["rouge2"].fmeasure) / 2


def oracle_labels(sentences: list[str], abstract: str) -> list[int]:
    """Greedy extractive oracle: repeatedly add whichever remaining sentence
    most improves ROUGE(1+2) of the selected set against the abstract (same
    idea as the BERTSUM paper's label-generation step). Converts the
    dataset's abstractive reference summary into binary sentence labels a
    classifier can actually learn from."""
    labels = [0] * len(sentences)
    selected: list[int] = []
    selected_text = ""
    best_score = 0.0

    for _ in range(min(ORACLE_SENTENCES, len(sentences))):
        best_i, best_gain = None, 0.0
        for i in range(len(sentences)):
            if i in selected:
                continue
            candidate = (selected_text + " " + sentences[i]).strip()
            gain = _rouge_avg(candidate, abstract) - best_score
            if gain > best_gain:
                best_i, best_gain = i, gain
        if best_i is None:
            break
        selected.append(best_i)
        selected_text = (selected_text + " " + sentences[best_i]).strip()
        best_score = _rouge_avg(selected_text, abstract)

    for i in selected:
        labels[i] = 1
    return labels


def load_docs(dataset_name: str, split: str, n_docs: int):
    """Streamed so only n_docs get downloaded, not the whole split."""
    dataset = load_dataset(dataset_name, split=split, streaming=True)
    for doc in itertools.islice(dataset, n_docs):
        sentences = split_sentences(doc["article"])[:MAX_SENTENCES_PER_DOC]
        if len(sentences) < 2:
            continue
        yield sentences, doc["abstract"]


def build_examples(split: str, n_docs_total: int) -> list[dict]:
    """n_docs_total split evenly across DATASET_NAMES -> flat list of
    {"text": sentence, "label": 0.0/1.0}."""
    examples = []
    per_dataset = n_docs_total // len(DATASET_NAMES)
    for dataset_name in DATASET_NAMES:
        for sentences, abstract in load_docs(dataset_name, split, per_dataset):
            labels = oracle_labels(sentences, abstract)
            examples.extend(
                {"text": s, "label": float(l)} for s, l in zip(sentences, labels)
            )
    return examples


class SentenceDataset(torch.utils.data.Dataset):
    def __init__(self, examples: list[dict], tokenizer):
        encodings = tokenizer(
            [e["text"] for e in examples],
            truncation=True,
            padding="max_length",
            max_length=MAX_SEQ_LEN,
        )
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = [e["label"] for e in examples]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.input_ids[idx]),
            "attention_mask": torch.tensor(self.attention_mask[idx]),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float),
        }


def main():
    tokenizer = BertTokenizerFast.from_pretrained(BASE_MODEL)
    model = BertForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=1, problem_type="regression"
    )

    print(f"Streaming {TRAIN_DOCS} training docs from {DATASET_NAMES}...")
    train_examples = build_examples("train", TRAIN_DOCS)
    print(f"Streaming {VAL_DOCS} validation docs...")
    val_examples = build_examples("validation", VAL_DOCS)

    positives = sum(e["label"] for e in train_examples)
    print(
        f"{len(train_examples)} train sentences "
        f"({positives:.0f} positive / {len(train_examples) - positives:.0f} negative)"
    )

    train_dataset = SentenceDataset(train_examples, tokenizer)
    val_dataset = SentenceDataset(val_examples, tokenizer)

    args = TrainingArguments(
        output_dir="models/bert_summarizer_ckpts",
        num_train_epochs=2,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=20,
        learning_rate=2e-5,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )
    trainer.train()

    model.save_pretrained(CHECKPOINT_DIR)
    tokenizer.save_pretrained(CHECKPOINT_DIR)
    print(f"\nSaved fine-tuned checkpoint to {CHECKPOINT_DIR}/")

    # Sanity check: reload from disk (validates the save/load round-trip,
    # not just the in-memory model) and confirm it scores oracle-positive
    # sentences higher, on average, than oracle-negative ones from a fresh
    # held-out doc — mirrors the assert-based sanity checks in the other
    # Part scripts (embed.py, retrieve.py, generate.py, verify.py).
    import bert_summarizer

    bert_summarizer._model = None
    bert_summarizer._tokenizer = None
    # arXiv (not PubMed) for this check — it's the domain the live test
    # paper actually failed on, so this is the more meaningful sanity check.
    sentences, abstract = next(load_docs("ccdv/arxiv-summarization", "test", 1))
    labels = oracle_labels(sentences, abstract)
    scores = bert_summarizer.score_sentences(sentences)

    pos_scores = [s for s, l in zip(scores, labels) if l == 1]
    neg_scores = [s for s, l in zip(scores, labels) if l == 0]
    pos_avg = sum(pos_scores) / len(pos_scores)
    neg_avg = sum(neg_scores) / len(neg_scores)

    print(f"\nheld-out doc: oracle-positive avg score = {pos_avg:.3f}, "
          f"oracle-negative avg score = {neg_avg:.3f}")
    assert pos_avg > neg_avg, (
        "expected the fine-tuned model to score oracle-selected sentences "
        "higher than the rest on a held-out document"
    )
    print("sanity check passed: model prefers oracle sentences on held-out data")


if __name__ == "__main__":
    main()
