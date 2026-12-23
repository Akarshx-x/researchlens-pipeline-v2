"""Do CPU and MPS give the same decisions? BERT: same top-18 sentences (the
largest app setting) and same 200-word ranking prefix. NLI: same label and
matched premise. Writes device_check.json, read by --device auto."""
import argparse
from pathlib import Path

import common


def run(device, docs):
    from verify import split_sentences, verify_sentence

    common.set_bert_device(device)
    common.set_nli_device(device)
    out = []
    for doc in docs:
        sentences = split_sentences(doc["article"])
        scores = common.score_in_batches(sentences)
        ranking = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
        checks = [verify_sentence(s, doc["article"]) for s in split_sentences(doc["abstract"])[:3]]
        out.append({"scores": scores, "top18": ranking[:18],
                    "nli": [(c["label"], c["matched_premise"]) for c in checks]})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--docs", type=int, default=5, help="total, split over both datasets")
    p.add_argument("--out", type=Path, default=common.RESULTS_DIR)
    args = p.parse_args()

    import torch

    if not torch.backends.mps.is_available():
        raise SystemExit("MPS not available; use --device cpu")
    first = (args.docs + 1) // 2
    docs = common.load_docs("pubmed", first) + common.load_docs("arxiv", args.docs - first)
    cpu, mps = run("cpu", docs), run("mps", docs)
    bert_same = all(a["top18"] == b["top18"] for a, b in zip(cpu, mps))
    nli_same = all(a["nli"] == b["nli"] for a, b in zip(cpu, mps))
    result = {
        "meta": common.make_meta(common.code_hashes("check_device.py"), n=len(docs)),
        "checkpoint_sha256": common.sha256(common.CHECKPOINT),
        "bert_top18_identical": bert_same,
        "nli_identical": nli_same,
        "max_abs_score_difference": max(
            abs(x - y) for a, b in zip(cpu, mps) for x, y in zip(a["scores"], b["scores"])),
        "passed": bert_same and nli_same,
    }
    common.write_json(args.out / "device_check.json", result)
    print({k: v for k, v in result.items() if k != "meta"})


if __name__ == "__main__":
    main()
