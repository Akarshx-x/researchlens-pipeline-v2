"""E3: the verifier on SciFact dev claims with their cited abstracts.
Positive class: SUPPORT. Negative: CONTRADICT or NOT_ENOUGH_INFO."""
import argparse
import json
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

import common

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
RAW = common.DATA_DIR / "scifact_download"
EXTRACTED = common.DATA_DIR / "scifact"
TOTALS = [50, 150, 300]
METHODS = ["shipped", "whole_abstract"] + [f"distract{t}" for t in TOTALS]
CLASSES = ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]


def fetch():
    archive = RAW / "data.tar.gz"
    if not archive.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, archive)
    if not (EXTRACTED / "data" / "claims_dev.jsonl").exists():
        EXTRACTED.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            tar.extractall(EXTRACTED, filter="data")
    return archive


def load():
    data = EXTRACTED / "data"
    corpus = {str(d["doc_id"]): d for d in common.read_jsonl(data / "corpus.jsonl")}
    claims = common.read_jsonl(data / "claims_dev.jsonl")
    for c in claims:
        labels = {e["label"] for ev in c.get("evidence", {}).values() for e in ev}
        c["gold"] = ("SUPPORT" if "SUPPORT" in labels else
                     "CONTRADICT" if "CONTRADICT" in labels else "NOT_ENOUGH_INFO")
        c["mixed"] = len(labels) > 1
    return corpus, claims


def distractors(corpus, claim, pool_ids, need):
    """Sentences from abstracts the claim does not cite. One seeded draw per
    claim, so the 50, 150 and 300 sets are nested."""
    from verify import split_sentences

    cited = {str(x) for x in claim["cited_doc_ids"]}
    rng = np.random.default_rng([common.SEED, claim["id"]])
    out = []
    for i in rng.permutation(len(pool_ids)):
        if pool_ids[i] not in cited:
            out.extend(split_sentences(" ".join(corpus[pool_ids[i]]["abstract"])))
        if len(out) >= need:
            return out[:need]
    return out


def whole_abstract(claim_text, abstract_text):
    from verify import get_model

    model = get_model()
    id2label = model.config.id2label
    probs = model.predict([(abstract_text, claim_text)], apply_softmax=True)[0]
    scores = {id2label[i]: float(probs[i]) for i in id2label}
    tokens = len(model.tokenizer(abstract_text, claim_text, verbose=False)["input_ids"])
    return {"label": max(scores, key=scores.get), "scores": scores,
            "truncated": tokens > (model.max_length or model.tokenizer.model_max_length)}


def evaluate(claim, corpus, pool_ids, method):
    from verify import split_sentences, verify_sentence

    abstract = "\n".join(" ".join(corpus[str(i)]["abstract"]) for i in claim["cited_doc_ids"])
    if method == "whole_abstract":
        r = whole_abstract(claim["claim"], abstract)
        return {"label": r["label"], "scores": r["scores"], "n_premises": 1,
                "truncated": r["truncated"]}
    source = abstract
    if method.startswith("distract"):
        total = int(method.removeprefix("distract"))
        need = max(0, total - len(split_sentences(abstract)))
        source = "\n".join([abstract] + distractors(corpus, claim, pool_ids, need))
    r = verify_sentence(claim["claim"], source)
    premises = split_sentences(source)
    return {"label": r["label"], "scores": r["scores"], "n_premises": len(premises),
            "matched_in_abstract": r["matched_premise"] in split_sentences(abstract)}


def prf(gold, pred):
    """gold, pred: boolean arrays. Returns precision, recall, F1."""
    tp = int((gold & pred).sum())
    precision = tp / pred.sum() if pred.sum() else 0.0
    recall = tp / gold.sum() if gold.sum() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return float(precision), float(recall), float(f1)


def summarise(rows):
    metrics = {}
    rng = np.random.default_rng(common.SEED)
    for method in METHODS:
        sel = sorted((r for r in rows if r["method"] == method), key=lambda r: r["id"])
        if not sel:
            continue
        gold = np.array([r["gold"] == "SUPPORT" for r in sel])
        pred = np.array([r["label"] == "entailment" for r in sel])
        draws = rng.integers(0, len(sel), size=(2000, len(sel)))
        boot = np.array([prf(gold[d], pred[d]) for d in draws])
        for j, (name, value) in enumerate(zip(["precision", "recall", "f1"], prf(gold, pred))):
            lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
            metrics[f"e3.{method}.{name}"] = {"mean": value, "lo": float(lo), "hi": float(hi),
                                              "n": len(sel)}
        for key, mask in [("tp", gold & pred), ("fp", ~gold & pred),
                          ("fn", gold & ~pred), ("tn", ~gold & ~pred)]:
            metrics[f"e3.{method}.{key}"] = int(mask.sum())
        for cls in CLASSES:
            of_class = [r for r in sel if r["gold"] == cls]
            if of_class:
                metrics[f"e3.{method}.{cls}.n"] = len(of_class)
                for label in ("entailment", "neutral", "contradiction"):
                    metrics[f"e3.{method}.{cls}.share_{label}"] = float(
                        np.mean([r["label"] == label for r in of_class]))
        metrics[f"e3.{method}.premises_mean"] = float(np.mean([r["n_premises"] for r in sel]))
        if method == "whole_abstract":
            metrics["e3.whole_abstract.truncated_inputs"] = sum(r["truncated"] for r in sel)
        else:
            metrics[f"e3.{method}.matched_premise_outside_abstract"] = sum(
                not r["matched_in_abstract"] for r in sel)
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, help="first n claims only (smoke test)")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    p.add_argument("--out", type=Path, default=common.RESULTS_DIR)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("I", "K"),
                   help="score every K-th claim, starting at I, into its own file")
    p.add_argument("--merge", action="store_true", help="only write e3.json from all shards")
    args = p.parse_args()

    archive = fetch()
    corpus, claims = load()
    claims = claims[:args.n]
    device = common.pick_device(args.device, args.out)
    hashes = common.code_hashes("e3_scifact.py")
    code = common.combined_hash(hashes)
    if not args.merge:
        part, parts = args.shard
        rows = common.Rows(args.out / f"e3_{part}.jsonl", code, ("id", "method"), args.fresh)
        common.set_nli_device(device)
        common.memoise_nli()
        pool_ids = sorted(corpus)
        mine = claims[part::parts]
        start = time.perf_counter()
        for k, claim in enumerate(mine, 1):
            # Largest set first: the smaller ones then come from the pair cache.
            for method in reversed(METHODS):
                if not rows.has(claim["id"], method):
                    rows.add({"id": claim["id"], "method": method, "gold": claim["gold"],
                              "mixed_evidence": claim["mixed"], "device": device,
                              **evaluate(claim, corpus, pool_ids, method)})
            if k % 10 == 0 or k == len(mine):
                print(f"{k}/{len(mine)} claims, {time.perf_counter() - start:.0f}s", flush=True)
        if parts > 1:
            return

    all_rows = [r for f in sorted(args.out.glob("e3_*.jsonl")) for r in common.read_jsonl(f)]
    assert {r["code"] for r in all_rows} == {code}, "shard files come from different code"
    done = {(r["id"], r["method"]) for r in all_rows}
    claims = [c for c in claims if all((c["id"], m) in done for m in METHODS)]
    device = "/".join(sorted({r["device"] for r in all_rows}))

    ids = {c["id"] for c in claims}
    common.write_json(args.out / "e3.json", {
        "meta": common.make_meta(
            hashes, device=device, n=len(claims), nli_model=common.NLI_MODEL_NOTE,
            dataset_url=URL, dataset_sha256=common.sha256(archive),
            class_counts={c: sum(x["gold"] == c for x in claims) for c in CLASSES},
            claims_with_mixed_evidence=sum(x["mixed"] for x in claims),
            notes=["premise = all cited abstracts of the claim",
                   "verified means top label is entailment, as in the app",
                   "distractor sets are nested and seeded per claim"]),
        "metrics": summarise([r for r in all_rows if r["id"] in ids]),
    })
    print(f"wrote {args.out / 'e3.json'}")


if __name__ == "__main__":
    main()
