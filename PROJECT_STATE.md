# ResearchLens — Pipeline v2 — Project State
**Single source of truth across all chat sessions.** Read this first in any new session — it should remove the need to re-explain context.

Last updated: Session 1 — Pushed to GitHub: github.com/Akarshx-x/researchlens-pipeline-v2 (public, separate from the old rejected-stack repo). Remaining step: connect Streamlit Community Cloud (manual, needs user's own login).

---

## Project Overview

Rebuild of the research paper summarizer using the assigned RAG toolchain (see
`PROPOSED_WORKFLOW.md` for full stage-by-stage reasoning), built in small,
independently-runnable parts instead of one large pipeline, so each stage can
be understood and verified before the next is added.

**Pipeline:**
```
PDF ─► LangChain loader + splitter ─► Sentence-Transformers embeddings
    ─► FAISS index ─► LangChain retriever ─► Llama 3 (generation)
    ─► DeBERTa NLI (verification pass) ─► Streamlit UI
```

**Tech stack (as of Session 1, after concerns raised — see Decision Log):**
| Component     | Tool                                              |
|---------------|----------------------------------------------------|
| LLM           | Llama 3 via **Groq API** (`ChatGroq`) — was Ollama/local |
| Embeddings    | **`all-MiniLM-L6-v2`** (Sentence-Transformers) — was `allenai-specter` |
| Vector DB     | FAISS                                              |
| Retrieval     | LangChain                                          |
| Verification  | DeBERTa NLI                                        |
| Frontend      | Streamlit                                          |
| Language      | Python                                             |

> `PROPOSED_WORKFLOW.md` has been updated (Session 1) to reflect both swaps —
> Stage 2 and Stage 5 now document the MiniLM/Groq reasoning inline, with a
> "Revised 15 Jul 2026" note at the top of the doc.

---

## Decision Log

Durable decisions and the reasoning behind them, so they don't get re-litigated
in a future session.

- **Groq instead of Ollama for Llama 3 generation.** Ollama needs a local
  daemon and ~4.7GB of model weights — both break on Streamlit Community
  Cloud's ~1GB RAM container, which is the deployment target for college
  presentations. Groq serves Llama 3 over an API, so the container never
  loads model weights. Still satisfies the brief ("Llama 3"), only the
  hosting mechanism changes. Needs a free Groq API key (`st.secrets` on
  Streamlit Cloud, `.env` locally). Ollama may stay as an optional local
  backend for offline dev behind the same LangChain interface, not the
  deploy path.
- **`all-MiniLM-L6-v2` instead of `allenai-specter` for embeddings.** SPECTER
  is trained for document-level (title+abstract) citation-pair similarity;
  this project needs chunk-level query→passage retrieval, a different
  granularity. MiniLM is trained on sentence/passage-pair retrieval tasks,
  is smaller (~80MB vs SPECTER's full BERT size), and is friendlier to the
  same RAM-constrained cloud container. Still a Sentence-Transformers model,
  so no deviation from the brief.
- **Built in numbered parts, not one pass.** Each part (see Milestone
  Tracker) is a standalone script that can be run and inspected on its own
  before being wired into the next stage — priority is understanding each
  stage, not speed of delivery.
- **Part 0 (scaffolding) stays first**, not deferred to the end — every later
  part needs a working venv/dependencies to run and check its output against.
- **Chunk size 1000 / overlap 200 for `RecursiveCharacterTextSplitter`.**
  Standard default for this splitter; produced 51 sane chunks from the
  9-page test PDF (`data/paper.pdf`) with visible overlap and no obviously
  broken splits. Revisit only if Part 3 retrieval quality suggests chunks
  are too coarse/fine — no evidence of that yet.
- **Groq key is a free-tier, personal-account key: 14,400 requests/day,
  6,000 tokens/minute** (confirmed live from the API's rate-limit response
  headers, 15 Jul 2026 — not from Groq's docs, which may quote different
  numbers). Fine for solo dev. **Once deployed, this budget is shared across
  every concurrent visitor to the app**, not per-user. **Done:**
  `generate.py` now has `safe_invoke(chain, question)`, which catches
  `groq.RateLimitError` and returns a friendly retry message instead of
  letting the chain raise. `app.py` (Part 6) should call `safe_invoke()`
  rather than `chain.invoke()` directly.
- **Secrets handling must change for deployment.** `.env` +
  `python-dotenv` (current setup) only works locally and won't exist on
  Streamlit Cloud. The old project already solved this for its Gemini key —
  reuse that exact pattern in Part 6's `app.py`:
  `st.secrets["GROQ_API_KEY"]` with a `try/except (KeyError,
  FileNotFoundError)` fallback to `""`. **Done (scaffold only):**
  `.streamlit/secrets.toml.example` created (gitignore already covered
  `.streamlit/secrets.toml` itself since Part 0). `build_rag_chain()` in
  `generate.py` now accepts an optional `groq_api_key` param so `app.py` can
  pass `st.secrets["GROQ_API_KEY"]` straight in later without changing this
  function. The standalone Part 1–5 scripts keep using `.env` — only
  `app.py` needs the `st.secrets` path, and that wiring itself still waits
  for Part 6.
- **Part 5's DeBERTa NLI model choice must stay small.** **Done:** used
  `cross-encoder/nli-deberta-v3-base` (not `deberta-large-mnli`) as planned.
- **NLI premise must be a single sentence, not a whole chunk.** Discovered
  in Part 5 testing: passing an entire ~1000-char retrieved chunk as the NLI
  premise diluted the signal to a flat "neutral" for every hypothesis
  tested, true or false — the model is trained on single-sentence
  premise/hypothesis pairs (SNLI/MultiNLI-style), not multi-topic
  paragraphs. Fix: `verify_sentence()` in `verify.py` splits the source text
  into individual sentences, scores the hypothesis against each one, and
  keeps whichever premise sentence gives the highest entailment score. This
  is the standard technique for long-premise NLI and fixed the issue
  completely — both real generated sentences then verified correctly
  (>99% entailment confidence) against their true matching source sentences.
- **NLI is sensitive to exact numeric/quantifier phrasing, not just factual
  correctness.** Also found in Part 5 testing: hypothesis "about 62 ms"
  scored as *contradiction* (96%) against premise "below 62 ms", even
  though a human would call that correct — the model reacts to the
  "about" vs. "below" wording mismatch, not the underlying number. Relatedly,
  "below 500 ms" scored as *entailment* against "below 62 ms" — which is
  actually correct NLI behavior (below 62 logically implies below 500), not
  a bug, but it means "different number" isn't automatically a valid
  adversarial test case. The real generated answers from `generate.py`
  happened to reuse the source's own phrasing ("below 62 ms," not "about 62
  ms") since the LLM is grounded in retrieved text, so this didn't cause
  false negatives in the Part 5 checkpoint — but it's a real limitation
  worth remembering if Part 6 sees verification flag a technically-true
  sentence as unverified: check whether it's a wording mismatch before
  assuming the LLM hallucinated.
- **Raw HTML passed to `st.markdown(..., unsafe_allow_html=True)` must start
  at column 0 on every line, or it silently mis-renders.** Found in Part 6:
  a welcome-card block written as a Python triple-quoted string indented to
  match the surrounding code (8 spaces) rendered its outer `<div>` fine but
  completely dropped the nested numbered-step `<div>`s — no error, just
  missing content. Confirmed via a live browser check, not guessed. Fix:
  build such HTML as flattened single-line f-strings (`"".join(...)` over a
  list), matching the pattern already used successfully for badges — never
  a Python-indented multi-line triple-quoted HTML block.
- **Streamlit's `var(--primary-color)` / `var(--secondary-background-color)`
  / `var(--text-color)` do not resolve at the document level in this
  Streamlit version (1.59.2).** Found in Part 6: a CSS-styled "step number"
  circle using `background: var(--primary-color)` rendered as fully
  invisible (transparent background, white text, on a white page) — the
  element existed with correct text/size, the CSS variable itself was just
  an empty string (confirmed via `getComputedStyle` in a live browser, both
  on `:root` and the app container). Fix: don't rely on these variables at
  all — use fixed, theme-neutral colors instead (low-opacity `rgba(120,120,120,…)`
  overlays for card/sentence backgrounds, a solid hex accent for the step
  circles). Worth remembering for any future Streamlit styling: don't trust
  Streamlit CSS variable docs/examples without verifying in this project's
  actual installed version.
- **NLI verification can flag a factually correct claim as "not clearly
  supported" when the source fact comes from a table, not prose.** Found in
  Part 6 while testing real chat answers: "The total system latency ... is
  61.7 ms, as shown in Table III" (accurate, matches the source) was flagged
  0/1 verified. Cause: `split_sentences()` (Part 5) splits on `. ! ?`, but a
  PDF-extracted table has no sentence-ending punctuation between rows, so
  the whole table collapsed into one garbled premise
  ("Stage Latency (ms) Event accumulation... Total 61.7 Power optimization
  employs..."). The NLI model, trained on grammatical prose, correctly
  doesn't recognize that blob as clearly entailing the claim. **Deliberately
  not fixed** — this is an honest limitation (verification appropriately
  uncertain, not falsely confident) worth keeping and mentioning in the
  project report, not silently patching around. A real fix would need
  table-aware chunking in Part 1, out of scope for now.
- **Summary needs 3 selectable lengths (Short/Long/One Page) — guide
  requirement, added post-Part-6.** `SUMMARY_LENGTHS` in `app.py` maps each
  length to a prompt and a retrieval `k` (3/6/10). A `st.radio` picker drives
  which one renders; each length's result is cached independently in
  `st.session_state.summaries` so flipping between already-generated lengths
  is instant (confirmed live: ~24ms, no re-call to Groq) instead of
  re-generating every time.
- **Plain top-k retrieval is unreliable for a "summarize the whole document"
  prompt, and this is a different failure mode than anything found in Parts
  1-5.** Discovered while testing the length feature: with `k=3`, the
  generated summary was "I don't know... appears to be a list of references
  and a brief biography of Diego Hernández" — retrieval pulled the *wrong*
  chunks entirely, not just diluted ones. Cause: unlike a real question
  ("what is the latency?"), a generic summarization instruction's embedding
  doesn't reliably land near the paper's actual content, so nearest-neighbor
  search over k=3 has real odds of missing it completely. `k=6`/`k=10`
  (Long/One Page) happened to avoid it by sheer volume — that's luck, not a
  fix, and not something to rely on. **Fix:** `anchored_summary_docs()` in
  `app.py` always force-includes `chunks[0]` (title+abstract — reliably the
  first chunk of virtually any academic paper's first page) in addition to
  whatever the retriever finds, for every length. Confirmed live: Short's
  "I don't know" became an accurate 3-sentence summary naming the paper's
  actual contribution (RSO detection, event-based camera, FPGA
  acceleration) once anchored. Applies to both the live (Groq) and offline
  (no-API-key) summary paths — both go through the same
  `anchored_summary_docs()` helper.
- **`generate.py`'s `safe_invoke()` widened from `(chain, question: str)` to
  `(chain, chain_input)`** to support `generate_summary()`'s hand-assembled
  `{"context": ..., "question": ...}` dict input (needed because anchoring
  bypasses the retriever step inside `build_rag_chain()`'s LCEL pipeline).
  Non-breaking — `chain.invoke()` already just forwarded whatever it was
  given; existing string-question call sites (chat, Part 4/5 checkpoints)
  are unaffected, re-verified by rerunning `generate.py` and `retrieve.py`
  directly after the change.
- **Tech-stack audit against `PROPOSED_WORKFLOW.md`: clean, no violations.**
  Cross-checked every stage's actual import/model name against the doc:
  `PyPDFLoader`+`RecursiveCharacterTextSplitter` (Part 1), `all-MiniLM-L6-v2`
  (Part 2, `embed.py` AND `retrieve.py`'s `HuggingFaceEmbeddings` both use
  it), `FAISS.from_documents()`+`.as_retriever()` (Part 3), LCEL retrieval
  chain (Part 4), `llama-3.1-8b-instant` via `ChatGroq` (Part 5),
  `cross-encoder/nli-deberta-v3-base` via `CrossEncoder` (Part 6), Streamlit
  with upload/summary/chat/badges (Part 7 — all match exactly). Grepped the
  whole codebase for every old-stack term (SciBERT, K-Means, pdfplumber,
  Gemini, sklearn, rouge, nltk, Ollama, SPECTER) — zero hits outside
  explanatory comments. `app.py`'s custom `anchored_summary_docs()` and
  `verify_answer()`/sentence-splitting are orchestration/glue around the
  named tools (not a competing hand-rolled system replacing one), so they
  don't trip the approval checklist's "no unnamed tools carrying core logic."
- **Found and fixed 4 real bugs via edge-case testing (all confirmed live in
  a browser, not just code review):**
  1. **Corrupt/non-PDF upload crashed with a raw traceback** (local file
     paths exposed in the UI) — `pypdf.errors.PdfStreamError`, unhandled.
     Fixed: `build_vectorstore_for_file()` now catches any parse failure and
     raises a new `UnusablePDFError` with a friendly message; the call site
     shows it via `st.error()` and stops instead of crashing.
  2. **Text-less PDF (e.g. scanned/image-only) crashed with `IndexError`** —
     `load_and_chunk()` returns `0` chunks for such a file, and `chunks[0]`
     (the abstract-anchor access) blew up on the empty list, one line before
     `FAISS.from_documents([])` would have anyway. Fixed: explicit empty-chunks
     check inside `build_vectorstore_for_file()`, same `UnusablePDFError` path.
  3. **Invalid/expired Groq API key crashed with a raw traceback** —
     `safe_invoke()` only caught `RateLimitError`, not
     `groq.AuthenticationError` (confirmed via the SDK's actual exception
     hierarchy: both inherit from `groq.GroqError`). Fixed: `safe_invoke()`
     now also catches `AuthenticationError` (specific message pointing at
     the key) and the `GroqError` base class generically (network/5xx/etc.,
     generic "couldn't reach Groq" message) as a catch-all beneath the two
     specific cases.
  4. **Verification badges ran on error messages, not just real answers** —
     once bug #3 was fixed, the friendly auth-error string got fed straight
     into `verify_answer()` and displayed with a nonsensical "N/N sentences
     verified" badge, since nothing distinguished "real generated answer"
     from "safe_invoke's own fallback string." Fixed: `generate.py` exports
     `is_error_message()`; `app.py`'s `answer_with_verification()` and
     `generate_summary()` check it and skip verification, tagging the result
     `is_error: True` so `render_verified_answer()` shows `st.error()`
     instead of a markdown+badge block.
  Also, while testing #3: the sidebar's "Groq connected" badge turned out to
  be misleading — it only checks that *a* key string is present, never that
  it actually works (a live validation call wasn't worth the cost just for
  a badge). Reworded to "Groq key configured" to stop overclaiming.
  Non-bugs also checked and confirmed fine: FAISS/LangChain gracefully
  returns fewer than `k` results when a paper has fewer chunks than
  requested (no crash), and removing an uploaded file via the sidebar's "×"
  cleanly returns to the welcome screen.
- **Deploying to Streamlit Community Cloud requires a GitHub remote.** This
  repo is currently local-only (`git init`, no remote configured).
  Intentionally still not done — creating a public GitHub repo and actually
  deploying only makes sense once Part 6 gives the app something to deploy;
  doing it now would mean pushing/deploying half a pipeline. Flagged here so
  it isn't forgotten as a last step, not done as part of this "deployment
  readiness" pass.
- **Final deployment-readiness checklist (Session 1, after the app was
  functionally complete + hardened) — all confirmed, all clean:**
  - `.env` and `.streamlit/secrets.toml` never appear anywhere in git
    history (`git log --all --full-history`), and no real API key string
    appears in any commit diff — checked directly, not assumed.
  - `.gitignore` correctly excludes `venv/`, `.env`, `.streamlit/secrets.toml`,
    `__pycache__/`, `*.pyc`, `.DS_Store`.
  - No hardcoded local absolute paths (`/Users/akarsh/...`) anywhere in the
    tracked `.py` files — grepped directly, zero hits.
  - `requirements.txt` byte-for-byte matches the actually-installed,
    actually-tested venv versions (`pip freeze` diffed against the file).
  - `gh` CLI is installed and authenticated (account `Akarshx-x`), so
    creating the repo and pushing is a single confirmed command away.
  - **Pushed.** First asked whether to push (public/private/not yet) — user
    initially chose to hold off, then came back next turn asking "should I
    push it" and raised a real question: they'd already pushed the *old*
    rejected-stack version to `github.com/Akarshx-x/research-paper-summarizer`
    (confirmed via that repo's `git remote -v` — single commit, 2026-07-10).
    Recommended a **separate new repo**, not modifying the old one: this
    project's git history is unrelated to the old repo's (would need a
    destructive force-push to combine them), and the old repo is actually
    useful to keep as evidence of the "before" state for the guide (backs up
    `PROPOSED_WORKFLOW.md`'s own "why we're redoing this" narrative). User
    agreed, chose the repo name (`researchlens-pipeline-v2`, matching the
    project's actual internal name/version rather than an ad hoc modifier)
    and visibility (public, matching the old repo) via explicit confirmation.
    Created and pushed:
    ```
    gh repo create researchlens-pipeline-v2 --public --source=. --remote=origin
    git push -u origin main
    ```
    Now live: **github.com/Akarshx-x/researchlens-pipeline-v2**. Verified
    post-push via `gh api .../git/trees/main` that the file list on GitHub
    exactly matches what's tracked locally — no `.env`, no `venv/`, no real
    `.streamlit/secrets.toml` leaked.
    After that, Streamlit Community Cloud connection is a manual step on
    Streamlit's own site (needs the user's own login — not something doable
    from here): share.streamlit.io → New app → pick the repo/branch
    (`main`) → main file path `app.py` → in Advanced settings, paste
    `GROQ_API_KEY` into the Secrets box (TOML format:
    `GROQ_API_KEY = "gsk_..."`) → Deploy.

---

## Milestone Tracker

| # | Part | Status | Output |
|---|------|--------|--------|
| 0 | Scaffolding — venv, git init, folder layout, `requirements.txt` | ✅ Complete | Working environment, all imports verified |
| 1 | Ingestion & chunking — LangChain loader + splitter | ✅ Complete | 51 chunked `Document` objects from `paper.pdf` |
| 2 | Embeddings — `all-MiniLM-L6-v2` | ✅ Complete | `(51, 384)` array, verified via cosine similarity |
| 3 | Vector store & retrieval — FAISS + LangChain retriever | ✅ Complete | Verified relevant top-k retrieval on a test query |
| 4 | Generation — Llama 3 via Groq, LangChain RAG chain | ✅ Complete | CLI script: question → grounded answer |
| 5 | Verification — DeBERTa NLI | ✅ Complete | Per-sentence entailment check vs. source chunk |
| 6 | Streamlit UI — upload, summary, chat, verification badges | ✅ Complete | Full app, all prior parts wired together, verified live in a browser |

---

## File Map

```
~/Desktop/ML/Claude/papersummarizer/
├── PROPOSED_WORKFLOW.md   ← architecture doc (Groq/MiniLM swaps applied)
├── PROJECT_STATE.md       ← this file
├── PROJECT_EXPLAINED.txt  ← guide Q&A prep: plain-language walkthrough + anticipated questions
├── README.md              ← setup instructions + layout
├── requirements.txt       ← pinned, installed & import-verified in venv/
├── .gitignore             ← venv/, __pycache__/, .env, secrets.toml
├── .env.example           ← GROQ_API_KEY placeholder (needed from Part 4)
├── ingest.py              ← Part 1 — done: load_and_chunk(), CHUNK_SIZE=1000/OVERLAP=200
├── embed.py               ← Part 2 — done: embed_chunks(), cosine_similarity()
├── retrieve.py            ← Part 3 — done: build_retriever() (FAISS + LangChain)
├── generate.py            ← Part 4 — done: build_rag_chain() (ChatGroq, LCEL) + safe_invoke() (429 handling)
├── verify.py              ← Part 5 — done: verify_sentence() (sentence-decomposed NLI)
├── app.py                 ← Part 6 — done: upload, 3-length summary (abstract-anchored), chat, verification badges
├── .vscode/settings.json  ← points Cursor/VS Code's Python interpreter at ./venv/bin/python
├── data/paper.pdf         ← test PDF, copied from the old project
├── .streamlit/
│   └── secrets.toml.example  ← template for GROQ_API_KEY; real secrets.toml is gitignored
└── venv/                  ← Python 3.13 virtual environment (gitignored)
```

---

## Session Log

Add a new entry at the top each session: what was done, what's next.

### Session 1 — 2026-07-15
**Did:**
- Reviewed the old project (`~/Desktop/ML/Claude/Research paper summarizer/`)
  and confirmed the tech stack in `PROPOSED_WORKFLOW.md` doesn't match what
  was actually built there (SciBERT/K-Means/PyTorch/Gemini vs. the assigned
  LangChain/FAISS/Llama3/DeBERTa stack).
- Decided to build the new stack in a fresh directory
  (`~/Desktop/ML/Claude/papersummarizer/`) rather than modify the old project
  in place, since the Streamlit deployment setup carries over but the
  pipeline internals are a near-total rewrite.
- Moved `PROPOSED_WORKFLOW.md` into the new folder.
- Proposed a 7-part build plan (Parts 0–6, see Milestone Tracker) so each
  pipeline stage can be understood independently.
- Raised and resolved two design concerns before writing any code: Ollama's
  cloud-deployment incompatibility (→ switch to Groq) and SPECTER's
  granularity mismatch for chunk-level retrieval (→ switch to MiniLM). See
  Decision Log.
- Created this file to track progress across sessions.

- Updated `PROPOSED_WORKFLOW.md` body text (Stages 2 and 5, build order,
  approval checklist) to reflect the Groq + MiniLM swaps.
- **Part 0 complete:** `git init` (branch `main`, no commits yet), venv
  created (Python 3.13.7), folder layout scaffolded (empty stage-stub
  scripts + `data/`), `requirements.txt` written unpinned then installed and
  frozen to exact resolved versions (see file — langchain 1.3.13, torch
  2.13.0, streamlit 1.59.2, etc.), all imports verified working in the venv.
  Copied `data/paper.pdf` from the old project as the test PDF.
- Noted one non-blocking item: `langchain-community` prints a deprecation
  warning on import (LangChain is migrating loaders to standalone packages)
  — not acted on, just flagged for Part 1 in case `PyPDFLoader`'s import
  path needs to change.

- **Part 1 complete:** `ingest.py` now has `load_and_chunk(pdf_path)` using
  `PyPDFLoader` + `RecursiveCharacterTextSplitter` (chunk_size=1000,
  chunk_overlap=200). Ran against `data/paper.pdf` (an FPGA/neuromorphic
  vision paper, 9 pages, two-column layout) — produced 51 chunks. Spot-
  checked first/middle/last chunks: splits look reasonable, overlap is
  visible, one chunk has a mid-word cut ("EV AS...") that's PDF-extraction
  noise from the two-column layout, not a splitter bug — not chased further.
  The `langchain-community` deprecation warning from Session 1 still prints
  but doesn't affect functionality; left as-is.

- **Part 2 complete:** `embed.py` has `embed_chunks()` (loads
  `all-MiniLM-L6-v2` via sentence-transformers, encodes chunk text to a
  `(N, 384)` numpy array) and a `cosine_similarity()` helper. Checkpoint:
  ran against the 51 chunks from Part 1 — two adjacent/overlapping chunks
  scored 0.6267 cosine similarity vs. 0.2952 for two far-apart chunks,
  confirming the embeddings track semantic/positional relatedness as
  expected. Model weights (~80MB) auto-download from Hugging Face on first
  run and cache locally after.

- **Part 3 complete:** `retrieve.py` has `build_retriever(chunks, k=3)` —
  builds a `FAISS.from_documents()` index using LangChain's
  `HuggingFaceEmbeddings` (same `all-MiniLM-L6-v2` model as Part 2, so
  retrieval and standalone embedding stay consistent) and returns
  `.as_retriever()`. Checkpoint query: "What is the total system latency of
  the pipeline?" — top-3 results all came from the correct section (page 3,
  Performance Optimization), including the exact latency-breakdown table
  with the answer (61.7 ms total). Strong signal retrieval is actually
  finding relevant content, not just similar-looking noise.
- Noted another non-blocking deprecation: LangChain's `HuggingFaceEmbeddings`
  (from `langchain_community.embeddings`) warns it's moving to a standalone
  `langchain-huggingface` package before 1.0. Not switched yet — same
  "flag, don't chase" treatment as the Part 1 `langchain-community` warning.
  Worth a cleanup pass later if these accumulate.

- Got a free Groq API key (console.groq.com/keys) and stored it in `.env`
  (gitignored, confirmed not tracked).
- **Part 4 complete:** `generate.py` has `build_rag_chain(retriever)` — an
  LCEL chain (`{context, question} | PROMPT | ChatGroq | StrOutputParser`)
  where `context` comes from piping the Part 3 retriever through a
  `format_docs()` joiner. Queried the live Groq API for available model IDs
  rather than guessing — found `llama-3.1-8b-instant` and
  `llama-3.3-70b-versatile`; using the 8B-instant one (matches the brief's
  "Llama 3" and the original plan's 8B sizing). Checkpoint: asked "What is
  the total system latency of the pipeline, and what dominates it?" — got
  back an accurate, grounded answer (~62 ms, dominated by data
  transfer/software processing, not the FPGA core) matching the source PDF.

- Discussed what deploying to Streamlit Community Cloud would require;
  logged four items in the Decision Log (Groq rate limits/shared quota,
  `st.secrets` handling, DeBERTa model size, GitHub remote).
- **Deployment-readiness pass** (everything actionable now, given Parts 5–6
  don't exist yet — deliberately *not* an actual deploy):
  - `generate.py`: added `safe_invoke()` (catches `groq.RateLimitError`,
    returns a friendly message) and made `build_rag_chain()` accept an
    optional `groq_api_key` param for Part 6 to pass `st.secrets` through.
    Re-ran the Part 4 checkpoint to confirm nothing broke.
  - Added `.streamlit/secrets.toml.example` (template only; the real
    `secrets.toml` was already gitignored since Part 0).
  - Added a "Deployment" section to `README.md` documenting the secrets
    pattern, rate limits, DeBERTa sizing decision, and CPU-torch handling —
    written now so it doesn't need to be reconstructed later.
  - Deliberately **not done**: creating a GitHub repo, pushing, or
    connecting Streamlit Cloud — there's no complete app to deploy yet
    (Parts 5–6 remain). Doing so now would mean deploying half a pipeline.

- **Part 5 complete:** `verify.py` has `verify_sentence(sentence,
  source_text)` using `cross-encoder/nli-deberta-v3-base`. Hit and fixed two
  real issues along the way (see Decision Log for full detail): (1) a whole
  chunk as premise diluted every NLI verdict to "neutral" — fixed by
  decomposing the source into sentences and keeping the best-matching one;
  (2) NLI is sensitive to exact numeric phrasing ("about" vs. "below"), and
  a naive "different number" adversarial test can accidentally be a true
  logical entailment rather than a contradiction ("below 500ms" is implied
  by "below 62ms") — fixed by using "exceeding 500 ms" instead. Checkpoint,
  run against the real Part 4 pipeline output: both actual generated
  sentences verified as entailment (>99% confidence) against their correct
  matching source sentences, and a deliberately false sentence ("exceeding
  500 ms") was correctly flagged as contradiction (98.6%).

- **Part 6 complete:** `app.py` — sidebar (PDF upload, `st.secrets`/`.env`
  Groq key detection with setup instructions when missing, pipeline-status
  badges), a landing/welcome card shown before any upload, an
  auto-generated summary on upload (via `SUMMARY_PROMPT`), and a chat panel
  — all wired to `build_retriever()`, `build_rag_chain(retriever,
  groq_api_key=...)`, `safe_invoke()`, and `verify_sentence()` from Parts
  1–5. Every generated answer (summary and chat) is split into sentences
  and verified, with a "`N/M` sentences verified" badge plus an expander
  showing each sentence's verdict and matched source excerpt. Graceful
  offline mode when no Groq key is configured — shows retrieved passages
  directly instead of crashing or blocking upload.
- **Actually launched and drove the app in a real (headless) browser**
  (Playwright, since `chromium-cli` wasn't available in this environment) —
  not just a syntax check. Verified: landing state, PDF upload + indexing,
  auto-summary with verification badges, and a live chat round-trip, all
  against the real Groq API (key was already configured from earlier this
  session) and the real `data/paper.pdf`. Found and fixed two real rendering
  bugs and documented one real (not-fixed) verification limitation — see
  Decision Log for full detail on all three.
- `requirements.txt` unchanged — Part 6 needed no new dependencies beyond
  what Part 0 already installed.

- Added `.vscode/settings.json` (`python.defaultInterpreterPath` →
  `./venv/bin/python`) so Cursor/VS Code auto-select the project venv
  instead of system Python — user switched to running the app via Cursor.
- **Guide requirement surfaced: summary needs 3 selectable lengths** (Short/
  Long/One Page), not just one fixed-length auto-summary. Implemented via
  `SUMMARY_LENGTHS` + a `st.radio` picker in `app.py`, each length cached
  independently per file so re-selecting an already-generated length is
  instant. While testing this, found and fixed a real retrieval-miss bug
  (Short's `k=3` could return "I don't know" because a generic summarization
  instruction doesn't reliably retrieve the paper's own content) via
  `anchored_summary_docs()`, which force-includes the paper's first chunk
  (title+abstract) regardless of what retrieval finds. Full detail in
  Decision Log. Re-verified all 6 parts' existing checkpoints still pass
  after the `retrieve.py` (`build_vectorstore()` split out) and `generate.py`
  (`safe_invoke()` signature widened) changes this required.
- Fixed a stale mislabeled section in this file (a "**Next:**" header had
  Part 6 "Did" content sitting under it from an earlier edit) — no content
  lost, just relabeled correctly.

- **Tech-stack audit: clean, no violations.** Verified every stage's
  actual model/import matches `PROPOSED_WORKFLOW.md` exactly, and grepped
  for every old-stack term — zero hits. Full detail in Decision Log.
- **Edge-case hardening pass: found and fixed 4 real bugs**, all confirmed
  live in a browser before and after the fix (corrupt PDF, text-less PDF,
  invalid API key, and verification badges running on error-message text
  instead of real answers). Also reworded the sidebar's overclaiming "Groq
  connected" badge to "Groq key configured." Full detail in Decision Log.
  Re-ran the entire existing test suite (upload/summary/chat flow, all 3
  summary lengths, file removal) after the fixes — all still pass.

- **Ran the final deployment-readiness checklist** (secrets never in git
  history, `.gitignore` correctness, no hardcoded local paths,
  `requirements.txt` matches the tested venv exactly, `gh` CLI
  authenticated). All clean — see the checklist in Decision Log for exact
  checks run. Asked whether to create the GitHub repo and push now; user
  chose to hold off ("get ready, don't push yet"). Exact command to run
  when ready is documented in the Decision Log entry above.
- **Wrote `PROJECT_EXPLAINED.txt`** — a plain-language guide-Q&A prep doc
  covering the full pipeline stage by stage, why each tool was chosen, how
  a single request flows end to end, the summary-length/abstract-anchoring
  fix story, the verification system's honest limitations (all 3, from
  Decision Log), the edge-case hardening done, deployment status, and an
  anticipated-questions section with prepared answers. Everything in it is
  drawn from facts already established and verified in this session — no
  new/unverified claims.

- **Pushed to GitHub** as a new, separate repo (not modifying the old
  rejected-stack repo — see Decision Log for the full reasoning and the
  exact commands used). Live at
  **github.com/Akarshx-x/researchlens-pipeline-v2** (public). Verified no
  secrets leaked and the remote file list matches local exactly.

**Next:**
- Code is fully built, hardened, deployed to GitHub. The only remaining
  step is manually connecting Streamlit Community Cloud (share.streamlit.io
  → New app → this repo, `main` branch, `app.py` → paste `GROQ_API_KEY`
  into Advanced settings → Secrets — full steps in the Decision Log entry
  above). Needs the user's own Streamlit login, not doable from here. Also
  optional/nice-to-have, not required: a report/deliverables pass per
  `PROPOSED_WORKFLOW.md`'s original build order, and clearing the two
  lingering LangChain deprecation warnings (`langchain-community`,
  `HuggingFaceEmbeddings`) noted in Parts 1 and 3.
