# Evaluation

Run from the project root with the project `venv/`. Seed 42. Each script writes
`eval/results/<name>.json` (date, code hashes, models, dataset revision, device, n,
metrics keyed by metric id). Rows are appended to `<name>.jsonl`, so rerunning the
same command resumes; after a code change add `--fresh`. Freeze the pipeline first.

```sh
P=venv/bin/python
$P eval/check_device.py                      # enables MPS for BERT/NLI if decisions match CPU
$P eval/e1_extractive.py                     # 100 test documents per dataset
$P eval/e2_summaries.py --systems bert_draft # no LLM needed
```

E2 uses `generate.get_llm()` (the `ollama` commands work only once it supports that backend); pick one (`LLM_BACKEND`/`LLM_MODEL` are set from the flags):

```sh
$P eval/e2_summaries.py --backend ollama --model llama3.1:8b            # 50 per dataset
$P eval/e2_summaries.py --backend ollama --model llama3.1:8b --n 3      # time it first
$P eval/e2_summaries.py --backend groq --model openai/gpt-oss-20b --allow-groq
    # 20 per dataset, article cut to 5000, at most 90 calls per run: rerun next day
```

```sh
$P eval/e3_scifact.py                        # downloads the official SciFact release
$P eval/e4_errors.py                         # after E2; writes e4_variants.csv
$P eval/e4_errors.py --exclude rejected.txt  # after spot-checking the variants
$P eval/e5_latency.py --backend ollama --model llama3.1:8b   # or no flag: no LLM stage
$P eval/e7_audit.py                          # audit_sheet.csv; only the user fills `label`
$P eval/make_results_md.py                   # results/RESULTS.md
$P eval/fig_architecture.py --llm-label "Llama 3.1 8B"
$P eval/fig_results.py                       # ROUGE, verifier and latency figures
venv/bin/streamlit run app.py                # in another terminal, then:
$P eval/screenshots.py                       # needs e5 to have downloaded the papers
```

As run on 2026-12-23 (reduced for time; each JSON states its n):

```sh
$P eval/e2_summaries.py --backend groq --model openai/gpt-oss-20b --allow-groq --n 10 --max-requests 60 --stage generate
$P eval/e2_summaries.py --stage verify --systems bert_llm lead10_llm llm_only --minutes 9   # rerun to add documents
$P eval/e2_summaries.py --stage summarise
$P eval/e3_scifact.py --shard 0 2 --device cpu & $P eval/e3_scifact.py --shard 1 2 --device mps
$P eval/e3_scifact.py --n 282 --merge
$P eval/e4_errors.py --n 40 --device cpu --exclude eval/results/e4_rejected.txt
$P eval/e5_latency.py --cpu --papers pone.0312623 pone.0285376
```

Smoke tests: add `--out <scratch dir>` and a small `--n`; E2 and E5 also accept
`--backend stub` (no model, not a result).

`--backend groq` uses the free daily quota. E6 (retraining) is not implemented.
E5 papers are five PLOS ONE articles; the script checks each PDF for the CC BY statement.
