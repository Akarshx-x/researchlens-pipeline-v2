"""E7: 60 random E2 sentences for the user to label. The verifier's verdict is
kept in a separate key file so it does not steer the labelling."""
import argparse
import csv
from pathlib import Path

import numpy as np

import common


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--out", type=Path, default=common.RESULTS_DIR)
    args = p.parse_args()

    sheet = args.out / "audit_sheet.csv"
    if sheet.exists():
        with open(sheet, newline="") as f:
            if any(r["label"].strip() for r in csv.DictReader(f)):
                raise SystemExit(f"{sheet} already has labels; not overwriting")
    from e2_summaries import read_checks

    pool = [(r, k, c) for r in read_checks(args.out).values()
            if r["system"] != "bert_draft" for k, c in enumerate(r["sentences"])]
    if not pool:
        raise SystemExit("no LLM sentences in e2.jsonl; run E2 first")
    order = np.random.default_rng(common.SEED).permutation(len(pool))[:args.n]
    with open(sheet, "w", newline="") as f, open(args.out / "audit_key.csv", "w", newline="") as g:
        w, key = csv.writer(f), csv.writer(g)
        w.writerow(["id", "sentence", "matched_premise", "label"])
        key.writerow(["id", "dataset", "index", "system", "sentence_no", "verifier_label"])
        for i, j in enumerate(order, 1):
            r, k, c = pool[j]
            w.writerow([i, c["sentence"], c["matched_premise"], ""])
            key.writerow([i, r["dataset"], r["index"], r["system"], k, c["label"]])
    print(f"wrote {len(order)} rows to {sheet}; label: supported / not supported (user only)")


if __name__ == "__main__":
    main()
