"""E2: end-to-end summaries. Generation and verification are stored in one row
per document and system."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import common
import llm as llm_mod

SYSTEMS = ["bert_draft", "bert_llm", "lead10_llm", "llm_only"]
METRICS = ["rouge1", "rouge2", "rougeL"]
LENGTH = "Long"
# (documents per dataset, article limit for llm_only in BERT wordpieces)
DEFAULTS = {"ollama": (50, 11000), "groq": (20, 5000), "stub": (2, 5000), "none": (50, None)}


def verify_all(answer: str, article: str) -> list:
    from verify import split_sentences, verify_sentence

    out = []
    for sentence in split_sentences(answer):
        r = verify_sentence(sentence, article)
        out.append({"sentence": sentence, "label": r["label"],
                    "verified": r["label"] == "entailment",
                    "matched_premise": r["matched_premise"],
                    "scores": r["scores"]})
    return out


def run_system(system, doc, llm, length_spec, cut):
    from langchain_core.documents import Document

    import bert_summarizer
    from verify import split_sentences

    article, extra = doc["article"], {}
    start = time.perf_counter()
    if system in ("bert_draft", "bert_llm"):
        draft = bert_summarizer.summarize([Document(page_content=article)],
                                          max_sentences=length_spec["max_sentences"])
    elif system == "lead10_llm":
        draft = " ".join(split_sentences(article)[:length_spec["max_sentences"]])
    extract_seconds = time.perf_counter() - start

    instruction = length_spec["length_instruction"]
    if system == "bert_draft":
        out = {"answer": draft, "seconds": 0.0, "tokens": {}}
    elif system == "llm_only":
        text, was_cut = llm_mod.truncate_words_by_tokens(article, cut)
        extra = {"article_cut": was_cut, "article_limit_wordpieces": cut}
        out = llm.invoke(llm.article_chain(), {"article": text, "length_instruction": instruction})
        extract_seconds = 0.0
    else:
        out = llm.invoke(llm.polish_chain(), {"draft": draft, "length_instruction": instruction})

    if "error" in out:
        return {"failed": out["error"], "sentences": [], **extra}
    num_ctx = llm.settings()["num_ctx"] if llm else None
    prompt_tokens = out["tokens"].get("input_tokens")
    return {
        "answer": out["answer"],
        **common.rouge(out["answer"], doc["abstract"]),
        "words": len(out["answer"].split()),
        "extract_seconds": extract_seconds,
        "llm_seconds": out["seconds"],
        "tokens": out["tokens"],
        "context_full": bool(num_ctx and prompt_tokens and prompt_tokens >= num_ctx - 1),
        "doc_sentences": len(split_sentences(article)),
        **extra,
    }


def read_checks(out: Path) -> dict:
    checks = {}
    for path in sorted(out.glob("e2_checks*.jsonl")):
        for r in common.read_jsonl(path):
            checks[(r["dataset"], r["index"], r["system"])] = r
    return checks


def verify_rows(rows, samples, args, device):
    """NLI check of stored answers against the full article, one document at a
    time across datasets, so stopping early leaves a balanced complete set."""
    common.set_nli_device(device)
    common.memoise_nli()
    part, parts = args.shard
    checks = common.Rows(args.out / f"e2_checks{part}.jsonl",
                         common.combined_hash(common.code_hashes()),
                         ("dataset", "index", "system"), args.fresh)
    by_key = {(r["dataset"], r["index"], r["system"]): r for r in rows}
    deadline = time.time() + args.minutes * 60 if args.minutes else None
    order = [(k, ds, docs[k]) for k in range(max(map(len, samples.values())))
             for ds, docs in samples.items() if k < len(docs)]
    for position, (k, ds, doc) in enumerate(order):
        if position % parts != part:
            continue
        if deadline and time.time() > deadline:
            print("time limit reached")
            break
        for system in args.systems:
            key = (ds, doc["index"], system)
            if key not in by_key or "failed" in by_key[key] or checks.has(*key):
                continue
            start = time.perf_counter()
            result = verify_all(by_key[key]["answer"], doc["article"])
            seconds = time.perf_counter() - start
            checks.add({"dataset": ds, "index": doc["index"], "system": system,
                        "sentences": result, "nli_seconds": seconds, "nli_device": device})
            print(f"{ds} doc {k + 1} {system}: {seconds:.1f}s for {len(result)} sentences",
                  flush=True)


def summarise(rows, datasets, systems):
    metrics = {}
    for ds in datasets:
        by_doc = {}
        for r in rows:
            if r["dataset"] == ds and r["system"] in systems:
                by_doc.setdefault(r["index"], {})[r["system"]] = r
        # A document where any system failed is dropped for all of them.
        docs = [d for d in by_doc.values()
                if len(d) == len(systems) and not any("failed" in r for r in d.values())]
        metrics[f"e2.{ds}.failed_docs"] = sum(
            any("failed" in r for r in d.values()) for d in by_doc.values())
        if not docs:
            continue
        for s in systems:
            prefix = f"e2.{ds}.{s}"
            for m in METRICS + ["words", "extract_seconds", "llm_seconds"]:
                if m not in docs[0][s]:
                    continue
                metrics[f"{prefix}.{m}"] = common.bootstrap([d[s][m] for d in docs])
            for key in ("input_tokens", "output_tokens"):
                values = [d[s]["tokens"][key] for d in docs if key in d[s]["tokens"]]
                if values:
                    metrics[f"{prefix}.{key}"] = common.bootstrap(values)
            # Compare the LLM systems on the documents checked for all of them.
            # The verbatim draft is verified separately (and possibly on fewer).
            group = [s] if s == "bert_draft" else [x for x in systems if x != "bert_draft"]
            done = [d for d in docs if all("sentences" in d[x] for x in group)]
            per_doc = [np.mean([c["verified"] for c in d[s]["sentences"]])
                       for d in done if d[s]["sentences"]]
            checks = [c for d in done for c in d[s]["sentences"]]
            metrics[f"{prefix}.verified_docs"] = len(done)
            if checks:
                metrics[f"{prefix}.verified_share_per_doc"] = common.bootstrap(per_doc)
                metrics[f"{prefix}.verified_sentences"] = sum(c["verified"] for c in checks)
                metrics[f"{prefix}.total_sentences"] = len(checks)
            if checks:
                metrics[f"{prefix}.nli_seconds"] = common.bootstrap(
                    [d[s]["nli_seconds"] for d in done])
            metrics[f"{prefix}.context_full_docs"] = sum(d[s]["context_full"] for d in docs)
        if "llm_only" in systems:
            metrics[f"e2.{ds}.llm_only.articles_cut"] = sum(d["llm_only"]["article_cut"] for d in docs)
        for other in ("lead10_llm", "llm_only"):
            if "bert_llm" in systems and other in systems:
                for m in METRICS:
                    metrics[f"e2.{ds}.diff.bert_llm_minus_{other}.{m}"] = common.bootstrap(
                        [d["bert_llm"][m] - d[other][m] for d in docs])
    return metrics


def main():
    p = argparse.ArgumentParser()
    llm_mod.add_arguments(p)
    p.add_argument("--n", type=int, help="documents per dataset (default depends on backend)")
    p.add_argument("--datasets", nargs="+", default=list(common.DATASETS))
    p.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS)
    p.add_argument("--article-limit", type=int, help="llm_only input, in BERT wordpieces")
    p.add_argument("--max-requests", type=int, help="stop after this many LLM calls (groq: 90)")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    p.add_argument("--out", type=Path, default=common.RESULTS_DIR)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--stage", choices=["all", "generate", "verify", "summarise"], default="all")
    p.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("I", "K"),
                   help="verify only every K-th document, starting at I")
    p.add_argument("--minutes", type=float, help="stop starting new documents after this")
    p.add_argument("--reserve", type=int, default=25,
                   help="groq: stop when this few requests remain today")
    args = p.parse_args()

    needs_llm = [s for s in args.systems if s != "bert_draft"]
    if args.stage in ("verify", "summarise"):
        needs_llm = []
    if needs_llm and args.backend == "none":
        sys.exit("choose --backend ollama|groq (or --systems bert_draft)")
    if args.backend == "stub" and args.out == common.RESULTS_DIR:
        sys.exit("stub output is not a result; pass --out <scratch dir>")
    llm = llm_mod.LLM(args) if needs_llm else None
    n, cut = DEFAULTS[args.backend]
    n, cut = args.n or n, args.article_limit or cut
    max_requests = args.max_requests or (90 if args.backend == "groq" else None)

    device = common.pick_device(args.device, args.out)
    hashes = common.code_hashes("e2_summaries.py", "llm.py")
    state = args.out / "e2_settings.json"
    if args.stage in ("all", "generate"):
        settings = llm.settings() if llm else {"backend": "none", "model": None, "num_ctx": None}
    else:
        saved = json.loads(state.read_text())
        settings, n, cut = saved["llm"], saved["n"], saved["cut"]
        n = args.n or n
    # A different model or input limit must not be mixed with earlier rows.
    code = common.combined_hash({**common.code_hashes(), "llm": f"{settings['backend']}/{settings['model']}",
                                 "cut": str(cut)})
    length_spec = common.summary_lengths()[LENGTH]
    samples = {ds: common.load_docs(ds, n) for ds in args.datasets}

    if args.stage in ("all", "generate"):
        common.write_json(state, {"llm": settings, "n": n, "cut": cut})
        rows = common.Rows(args.out / "e2.jsonl", code, ("dataset", "index", "system"), args.fresh)
        common.set_bert_device(device)
        stop = False
        for k in range(n):  # alternate datasets so a stopped run stays balanced
            for ds, docs in samples.items():
                if k >= len(docs) or stop:
                    continue
                doc = docs[k]
                for system in args.systems:
                    if rows.has(ds, doc["index"], system):
                        continue
                    if system != "bert_draft":
                        left = llm.remaining_requests
                        if (max_requests and llm.requests >= max_requests) or (
                                left is not None and left <= args.reserve):
                            print(f"request cap reached (made {llm.requests}, left today {left})")
                            stop = True
                            break
                    result = run_system(system, doc, llm, length_spec, cut)
                    rows.add({"dataset": ds, "index": doc["index"], "system": system, **result})
                    left = llm.remaining_requests if llm else None
                    print(f"{ds} {k + 1}/{n} {system}: "
                          + (f"FAILED {result['failed']}" if "failed" in result
                             else f"llm {result['llm_seconds']:.1f}s")
                          + f" (calls {llm.requests if llm else 0}, left today {left})", flush=True)
        if args.stage == "generate":
            return
    all_rows = common.read_jsonl(args.out / "e2.jsonl")
    if {r["code"] for r in all_rows} != {code}:
        sys.exit("e2.jsonl was written by different code or settings")
    if args.stage in ("all", "verify"):
        verify_rows(all_rows, samples, args, device)
        if args.stage == "verify":
            return
    checks = read_checks(args.out)
    for r in all_rows:
        c = checks.get((r["dataset"], r["index"], r["system"]))
        if c:
            r["sentences"], r["nli_seconds"] = c["sentences"], c["nli_seconds"]

    wanted = {(ds, d["index"]) for ds, docs in samples.items() for d in docs}
    selected = [r for r in all_rows if (r["dataset"], r["index"]) in wanted]
    present = [s for s in SYSTEMS if any(r["system"] == s for r in selected)]
    metrics = summarise(selected, args.datasets, present)
    common.write_json(args.out / "e2.json", {
        "meta": common.make_meta(
            hashes, device=device, llm=settings, length_setting=LENGTH,
            llm_calls_stored=sum(r["system"] != "bert_draft" for r in selected),
            article_limit_wordpieces=cut,
            n_requested=n,
            n={ds: metrics.get(f"e2.{ds}.{present[0]}.rouge1", {}).get("n", 0)
               for ds in args.datasets},
            datasets={ds: common.DATASETS[ds] for ds in args.datasets},
            sampling_rule=common.SAMPLING_RULE,
            nli_model=common.NLI_MODEL_NOTE,
            notes=["verified share is a proxy from the NLI checker, not a factuality measure",
                   "bert_draft sentences are copied from the source, so near-100% is expected",
                   "ROUGE, length and LLM time use every document with all four systems; verified "
                   "share uses only the documents checked (verified_docs), cut for time",
                   "nli_seconds mixes CPU and MPS runs on a loaded machine: not a latency result",
                   "llm_only: arXiv document 10 is missing (request cap), so arXiv n is 9"]),
        "metrics": metrics,
    })
    print(f"wrote {args.out / 'e2.json'}")


if __name__ == "__main__":
    main()
