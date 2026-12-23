"""E4 (synthetic): change a number in, or negate, sentences the verifier
accepted in E2, and count how many variants it flags."""
import argparse
import csv
import re
from pathlib import Path

import numpy as np

import common

NUMBER = re.compile(r"(?<![\w.\[\-])\d+(?:\.\d+)?(?![\w\]\-])")
AUX = re.compile(r"\b(is|are|was|were|has|have|had|can|could|will|would|may|might|should|does|do|did)\b",
                 re.IGNORECASE)


def change_number(sentence):
    m = NUMBER.search(sentence)
    if not m:
        return None
    text = m.group()
    value = float(text)
    if "." in text:
        new = f"{value * 1.5 + 1:.{len(text.split('.')[1])}f}"
    elif 1900 <= value <= 2100:  # a year
        new = str(int(value) - 7)
    else:
        new = str(int(value) * 2 + 3)
    return sentence[:m.start()] + new + sentence[m.end():]


def negate(sentence):
    if re.search(r"\b(not|no|never|cannot)\b|n't\b", sentence, re.IGNORECASE):
        removed = re.sub(r"\s\bnot\b", "", sentence, count=1)
        return removed if removed != sentence else None
    m = AUX.search(sentence)
    if not m:
        return None
    word = m.group()
    return sentence[:m.start()] + ("cannot" if word.lower() == "can" else word + " not") + sentence[m.end():]


def normalise(text):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def candidates(e2_rows):
    """Accepted LLM sentences that are not copied from their source."""
    docs = {}
    for ds in {r["dataset"] for r in e2_rows}:
        indices = {r["index"] for r in e2_rows if r["dataset"] == ds}
        n = 1
        while True:  # E2 documents are the first ones of the fixed sample
            sample = common.load_docs(ds, n)
            if indices <= {d["index"] for d in sample} or len(sample) < n:
                break
            n *= 2
        docs.update({(ds, d["index"]): d["article"] for d in sample})
    out = []
    for r in e2_rows:
        if r["system"] == "bert_draft":
            continue
        source = normalise(docs[(r["dataset"], r["index"])])
        for k, c in enumerate(r["sentences"]):
            s = c["sentence"]
            if c["verified"] and len(s.split()) >= 6 and normalise(s) not in source:
                out.append({"id": f"{r['dataset']}-{r['index']}-{r['system']}-{k}",
                            "sentence": s, "key": (r["dataset"], r["index"])})
    return out, docs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100, help="accepted sentences to sample")
    p.add_argument("--exclude", type=Path,
                   help="file of variant ids rejected at spot check, one per line")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    p.add_argument("--in", dest="src", type=Path, help="E2 rows (default <out>/e2.jsonl)")
    p.add_argument("--out", type=Path, default=common.RESULTS_DIR)
    args = p.parse_args()

    from verify import verify_sentence

    if args.src:
        e2_rows = common.read_jsonl(args.src)
    else:
        from e2_summaries import read_checks

        checks = read_checks(args.out)
        e2_rows = [{**r, "sentences": checks[k]["sentences"]}
                   for r in common.read_jsonl(args.out / "e2.jsonl")
                   if (k := (r["dataset"], r["index"], r["system"])) in checks]
    if not e2_rows:
        raise SystemExit("no E2 rows; run e2_summaries.py first")
    pool, docs = candidates(e2_rows)
    order = np.random.default_rng(common.SEED).permutation(len(pool))
    sample = [pool[i] for i in order[:args.n]]
    rejected = set(args.exclude.read_text().split()) if args.exclude else set()
    device = common.pick_device(args.device, args.out)
    common.set_nli_device(device)

    variants = []
    for item in sample:
        for kind, fn in [("number", change_number), ("negation", negate)]:
            changed = fn(item["sentence"])
            vid = f"{item['id']}-{kind}"
            if changed and vid not in rejected:
                r = verify_sentence(changed, docs[item["key"]])
                variants.append({"variant_id": vid, "kind": kind, "original": item["sentence"],
                                 "variant": changed, "label": r["label"],
                                 "flagged": r["label"] != "entailment",
                                 "matched_premise": r["matched_premise"]})

    metrics = {"e4.accepted_candidates": len(pool), "e4.sampled_sentences": len(sample),
               "e4.rejected_at_spot_check": len(rejected)}
    for kind in ("number", "negation"):
        sel = [v["flagged"] for v in variants if v["kind"] == kind]
        if sel:
            metrics[f"e4.{kind}.flagged_share"] = common.bootstrap(sel)
            metrics[f"e4.{kind}.flagged"] = int(sum(sel))
    if variants:
        with open(args.out / "e4_variants.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(variants[0]))
            w.writeheader()
            w.writerows(variants)
    common.write_json(args.out / "e4.json", {
        "meta": common.make_meta(
            common.code_hashes("e4_errors.py"), device=device, nli_model=common.NLI_MODEL_NOTE,
            synthetic=True, spot_checked=bool(args.exclude),
            e2_rows_code=sorted({r["code"] for r in e2_rows}),
            notes=["variants are made by script (synthetic errors)",
                   "sentences found verbatim in the source are excluded"]),
        "metrics": metrics,
    })
    print(f"{len(variants)} variants; wrote {args.out / 'e4.json'} and e4_variants.csv")


if __name__ == "__main__":
    main()
