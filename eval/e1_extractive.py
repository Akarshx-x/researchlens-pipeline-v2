"""E1: extractive quality against the paper's own abstract."""
import argparse
import time
from pathlib import Path

import numpy as np

import common

BUDGET = 200  # words
RANDOM_SEEDS = range(5)
SYSTEMS = ["lead3", "lead", "random", "textrank", "bert_all", "bert_first40",
           "bert_untuned", "oracle"]
RANKED = ["lead", "textrank", "bert_all", "bert_untuned"]  # AUC and P@3
METRICS = ["rouge1", "rouge2", "rougeL"]


def budgeted(sentences, order, budget=BUDGET):
    """Add sentences in rank order up to `budget` words, cut the last one added
    to fit, then restore reading order (as the app does)."""
    chosen, used = {}, 0
    for i in order:
        words = sentences[i].split()
        chosen[i] = " ".join(words[:budget - used])
        used += min(len(words), budget - used)
        if used >= budget:
            break
    return " ".join(chosen[i] for i in sorted(chosen))


def ranked(scores):
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)


def textrank_scores(sentences):
    import networkx as nx
    from sklearn.feature_extraction.text import TfidfVectorizer

    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform(sentences)
    except ValueError:  # no vocabulary left
        return [0.0] * len(sentences)
    similarity = (matrix @ matrix.T).toarray()
    np.fill_diagonal(similarity, 0)
    ranks = nx.pagerank(nx.from_numpy_array(similarity), max_iter=500)
    return [ranks[i] for i in range(len(sentences))]


def untuned_scorer(device):
    """bert-base-uncased with a freshly initialised one-output head."""
    import torch
    from transformers import BertForSequenceClassification, BertTokenizerFast
    from train_bert_summarizer import BASE_MODEL
    from bert_summarizer import MAX_SEQ_LEN

    torch.manual_seed(common.SEED)
    tokenizer = BertTokenizerFast.from_pretrained(BASE_MODEL)
    model = BertForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=1, problem_type="regression").to(device).eval()

    def score(sentences):
        out = []
        for i in range(0, len(sentences), 64):
            enc = tokenizer(sentences[i:i + 64], truncation=True, padding=True,
                            max_length=MAX_SEQ_LEN, return_tensors="pt").to(device)
            with torch.no_grad():
                out.extend(model(**enc).logits[:, 0].tolist())
        return out

    return score


def ranking_quality(scores, labels):
    from sklearn.metrics import roc_auc_score

    if not 0 < sum(labels) < len(labels):
        return {}
    return {"auc": float(roc_auc_score(labels, scores)),
            "p_at_3": sum(labels[i] for i in ranked(scores)[:3]) / 3}


def evaluate(doc, untuned):
    from train_bert_summarizer import MAX_SENTENCES_PER_DOC, oracle_labels
    from verify import split_sentences

    s = split_sentences(doc["article"])
    ref = doc["abstract"]
    seconds = {}

    def timed(name, fn):
        start = time.perf_counter()
        value = fn()
        seconds[name] = time.perf_counter() - start
        return value

    scores = {
        "lead": [-i for i in range(len(s))],
        "textrank": timed("textrank", lambda: textrank_scores(s)),
        "bert_all": timed("bert_all", lambda: common.score_in_batches(s)),
        "bert_untuned": timed("bert_untuned", lambda: untuned(s)),
    }
    labels = timed("oracle", lambda: oracle_labels(s, ref))
    texts = {name: budgeted(s, ranked(v)) for name, v in scores.items()}
    texts["lead3"] = " ".join(s[:3])
    texts["bert_first40"] = budgeted(s, ranked(scores["bert_all"][:MAX_SENTENCES_PER_DOC]))
    # The oracle keeps its own length (up to 3 sentences).
    texts["oracle"] = " ".join(x for x, label in zip(s, labels) if label)

    for name in SYSTEMS:
        if name == "random":
            per_seed = []
            for seed in RANDOM_SEEDS:
                order = np.random.default_rng([seed, doc["index"]]).permutation(len(s))
                text = budgeted(s, order)
                q = common.rouge(text, ref)
                q["words"] = len(text.split())
                per_seed.append(q)
            keys = set.intersection(*(set(q) for q in per_seed))
            row = {k: float(np.mean([q[k] for q in per_seed])) for k in keys}
        else:
            row = common.rouge(texts[name], ref)
            row["words"] = len(texts[name].split())
            if name in RANKED:
                row.update(ranking_quality(scores[name], labels))
        yield name, {**row, "doc_sentences": len(s), "seconds": seconds.get(name)}


def summarise(rows, datasets):
    metrics = {}
    for ds in datasets:
        by_doc = {}
        for r in rows:
            if r["dataset"] == ds:
                by_doc.setdefault(r["index"], {})[r["system"]] = r
        docs = [d for d in by_doc.values() if len(d) == len(SYSTEMS)]
        if not docs:
            continue
        for system in SYSTEMS:
            for m in METRICS + ["words", "auc", "p_at_3"]:
                values = [d[system][m] for d in docs if m in d[system]]
                if values:
                    metrics[f"e1.{ds}.{system}.{m}"] = common.bootstrap(values)
        for a, b in [("bert_all", "lead"), ("bert_all", "textrank"), ("bert_all", "bert_untuned")]:
            for m in METRICS:
                metrics[f"e1.{ds}.diff.{a}_minus_{b}.{m}"] = common.bootstrap(
                    [d[a][m] - d[b][m] for d in docs])
        metrics[f"e1.{ds}.doc_sentences_median"] = float(
            np.median([d["lead"]["doc_sentences"] for d in docs]))
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100, help="documents per dataset")
    p.add_argument("--datasets", nargs="+", default=list(common.DATASETS))
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    p.add_argument("--out", type=Path, default=common.RESULTS_DIR)
    p.add_argument("--fresh", action="store_true")
    args = p.parse_args()

    device = common.pick_device(args.device, args.out)
    hashes = common.code_hashes("e1_extractive.py")
    rows = common.Rows(args.out / "e1.jsonl", common.combined_hash(hashes),
                       ("dataset", "index", "system"), args.fresh)
    common.set_bert_device(device)
    untuned = untuned_scorer(device)

    sample = {}
    for ds in args.datasets:
        docs = common.load_docs(ds, args.n)
        sample[ds] = [{"index": d["index"], "sha256": d["sha256"]} for d in docs]
        for k, doc in enumerate(docs, 1):
            if all(rows.has(ds, doc["index"], s) for s in SYSTEMS):
                continue
            start = time.perf_counter()
            for system, result in list(evaluate(doc, untuned)):
                if not rows.has(ds, doc["index"], system):
                    rows.add({"dataset": ds, "index": doc["index"], "system": system, **result})
            print(f"{ds} {k}/{len(docs)} index={doc['index']} {time.perf_counter() - start:.1f}s",
                  flush=True)

    wanted = {(ds, d["index"]) for ds in sample for d in sample[ds]}
    metrics = summarise([r for r in rows.rows if (r["dataset"], r["index"]) in wanted],
                        args.datasets)
    common.write_json(args.out / "e1.json", {
        "meta": common.make_meta(
            hashes, device=device, n={ds: len(v) for ds, v in sample.items()},
            sampling_rule=common.SAMPLING_RULE, budget_words=BUDGET,
            datasets={ds: common.DATASETS[ds] for ds in args.datasets},
            models=["models/bert_summarizer", "bert-base-uncased (untuned check)"],
            notes=["candidates are split_sentences(article); the app's chunk-overlap "
                   "handling does not apply to dataset text",
                   "bert_first40 has no AUC/P@3: it does not rank the whole document",
                   f"bootstrap: {common.BOOTSTRAP_N} resamples over documents"]),
        "documents": sample,
        "metrics": metrics,
    })
    print(f"wrote {args.out / 'e1.json'}")


if __name__ == "__main__":
    main()
