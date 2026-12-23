"""E5: seconds per pipeline stage on 5 CC BY papers (PLOS ONE), cold (new
process, includes model loading) and warm (second pass in the same process).
Uses the app's default devices, not the E1-E3 device choice."""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

import common
import llm as llm_mod

PAPERS_DIR = common.DATA_DIR / "papers"
PAPERS = ["10.1371/journal.pone.0357890", "10.1371/journal.pone.0341596",
          "10.1371/journal.pone.0312623", "10.1371/journal.pone.0304057",
          "10.1371/journal.pone.0285376"]
PDF_URL = "https://journals.plos.org/plosone/article/file?id={}&type=printable"


def paper_path(doi):
    return PAPERS_DIR / (doi.split("/")[1] + ".pdf")


def fetch():
    """Download once and confirm each PDF states the CC BY licence."""
    from pypdf import PdfReader

    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    info = []
    for doi in PAPERS:
        path = paper_path(doi)
        if not path.exists():
            urllib.request.urlretrieve(PDF_URL.format(doi), path)
        reader = PdfReader(path)
        text = " ".join(" ".join(pg.extract_text() for pg in reader.pages[:3]).split())
        if "Creative Commons Attribution" not in text:
            raise SystemExit(f"{path}: CC BY statement not found; do not use this file")
        info.append({"doi": doi, "title": reader.metadata.title, "pages": len(reader.pages),
                     "licence": "CC BY (stated in the PDF)", "url": PDF_URL.format(doi),
                     "sha256": common.sha256(path)})
    return info


def one_pass(pdf, llm, length_spec):
    from bert_summarizer import summarize
    from ingest import load_and_chunk
    from retrieve import build_vectorstore
    from verify import split_sentences, verify_sentence

    t = {}

    def timed(name, fn):
        start = time.perf_counter()
        value = fn()
        t[name] = time.perf_counter() - start
        return value

    chunks = timed("ingest", lambda: load_and_chunk(str(pdf)))
    store = timed("embed_index", lambda: build_vectorstore(chunks))
    timed("retrieval", lambda: store.as_retriever(search_kwargs={"k": 3}).invoke(
        "methodology approach method model algorithm"))
    draft = timed("bert_extract",
                  lambda: summarize(chunks, max_sentences=length_spec["max_sentences"]))
    answer = draft
    if llm:
        out = timed("llm_rewrite", lambda: llm.invoke(llm.polish_chain(), {
            "draft": draft, "length_instruction": length_spec["length_instruction"]}))
        if "error" in out:
            raise SystemExit(out["error"])
        answer = out["answer"]
    source = "\n".join(c.page_content for c in chunks)  # as app.verify_answer does
    sentences = split_sentences(answer)
    timed("nli_verify" if llm else "nli_verify_draft",
          lambda: [verify_sentence(s, source) for s in sentences])
    return {"seconds": t, "chunks": len(chunks), "premises": len(split_sentences(source)),
            "sentences_checked": len(sentences)}


def worker(args):
    start = time.perf_counter()
    import bert_summarizer
    import retrieve
    import verify
    llm = llm_mod.LLM(args) if args.backend != "none" else None
    spec = common.summary_lengths()["Long"]
    imports = time.perf_counter() - start

    loads = {}
    for name, fn in [("load_embedder", retrieve.get_embedding_function),
                     ("load_bert", bert_summarizer.get_model_and_tokenizer),
                     ("load_nli", verify.get_model)]:
        t0 = time.perf_counter()
        model = fn()
        if args.cpu:  # otherwise the app's defaults (embedder and NLI pick MPS on a Mac)
            if name == "load_nli":
                model.to("cpu")
            elif name == "load_embedder":
                getattr(model, "_client", getattr(model, "client", None)).to("cpu")
        loads[name] = time.perf_counter() - t0
    cold = one_pass(args.worker, llm, spec)
    cold["seconds"] = {"imports": imports, **loads, **cold["seconds"]}
    warm = one_pass(args.worker, llm, spec)
    devices = {"bert": str(bert_summarizer.get_model_and_tokenizer()[0].device),
               "nli": str(verify.get_model().device)}
    print("RESULT " + json.dumps({"cold": cold, "warm": warm, "devices": devices,
                                  "llm": llm.settings() if llm else None}))


def main():
    p = argparse.ArgumentParser()
    llm_mod.add_arguments(p)
    p.add_argument("--n", type=int, default=len(PAPERS))
    p.add_argument("--cpu", action="store_true", help="force the embedder and NLI onto CPU")
    p.add_argument("--papers", nargs="+", metavar="DOI_SUFFIX",
                   help="only these papers, e.g. pone.0312623")
    p.add_argument("--out", type=Path, default=common.RESULTS_DIR)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        return worker(args)
    if args.backend == "stub" and args.out == common.RESULTS_DIR:
        sys.exit("stub output is not a result; pass --out <scratch dir>")

    info = fetch()
    if args.papers:
        info = [x for x in info if x["doi"].endswith(tuple(args.papers))]
    info = info[:args.n]
    hashes = common.code_hashes("e5_latency.py", "llm.py")
    code = common.combined_hash({**hashes, "llm": f"{args.backend}/{args.model}"})
    rows = common.Rows(args.out / "e5.jsonl", code, ("doi",), args.fresh)
    for paper in info:
        if rows.has(paper["doi"]):
            continue
        cmd = [sys.executable, __file__, "--worker", str(paper_path(paper["doi"])),
               "--backend", args.backend]
        cmd += ["--model", args.model] if args.model else []
        cmd += ["--cpu"] if args.cpu else []
        cmd += ["--allow-groq"] if args.allow_groq else []
        done = subprocess.run(cmd, capture_output=True, text=True)
        line = next((x for x in done.stdout.split("\n") if x.startswith("RESULT ")), None)
        if not line:
            sys.exit(f"worker failed for {paper['doi']}:\n{done.stderr[-2000:]}")
        result = json.loads(line[7:])
        rows.add({"doi": paper["doi"], **result})
        print(f"{paper['doi']}: cold {sum(result['cold']['seconds'].values()):.1f}s, "
              f"warm {sum(result['warm']['seconds'].values()):.1f}s", flush=True)

    sel = [r for r in rows.rows if r["doi"] in {x["doi"] for x in info}]
    metrics = {}
    for phase in ("cold", "warm"):
        for stage in sel[0][phase]["seconds"]:
            values = [r[phase]["seconds"][stage] for r in sel]
            metrics[f"e5.{phase}.{stage}.seconds"] = {
                "mean": float(np.mean(values)), "min": float(min(values)),
                "max": float(max(values)), "n": len(values)}
        totals = [sum(r[phase]["seconds"].values()) for r in sel]
        metrics[f"e5.{phase}.total.seconds"] = {
            "mean": float(np.mean(totals)), "min": float(min(totals)),
            "max": float(max(totals)), "n": len(totals)}
    for key in ("chunks", "premises", "sentences_checked"):
        metrics[f"e5.{key}_mean"] = float(np.mean([r["warm"][key] for r in sel]))
    common.write_json(args.out / "e5.json", {
        "meta": common.make_meta(
            hashes, n=len(sel), device=sel[0]["devices"], llm=sel[0]["llm"], papers=info,
            notes=([f"reduced for time: {len(sel)} of the {len(PAPERS)} papers"
                    + (" (the two shortest)" if args.papers else "")] if len(sel) < len(PAPERS) else [])
            + ["cold = new process including imports and model loads; the OS file cache "
                   "and downloaded weights are already warm",
                   "without an LLM backend the NLI stage checks the extractive draft",
                   "retrieval quality was not evaluated: no approved question set",
               "measured on a shared laptop with other applications open and memory in swap"]
            + (["embedder and NLI forced to CPU: the app's default MPS stalled in GPU waits "
                "with memory in swap, so these are not the app's default devices"]
               if args.cpu else [])),
        "metrics": metrics,
    })
    print(f"wrote {args.out / 'e5.json'}")


if __name__ == "__main__":
    main()
