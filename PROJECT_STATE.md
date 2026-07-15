# ResearchLens — Pipeline v2 — Project State
**Single source of truth across all chat sessions.** Read this first in any new session — it should remove the need to re-explain context.

Last updated: Session 1 — Part 4 complete + deployment-readiness pass (secrets scaffold, rate-limit handling, deployment docs). Parts 5–6 still not started.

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
- **Part 5's DeBERTa NLI model choice must stay small.**
  `microsoft/deberta-large-mnli` (~1.5GB) risks recreating the exact RAM-wall
  problem that ruled out Ollama. Default to the smaller alternative already
  named in `PROPOSED_WORKFLOW.md`, `cross-encoder/nli-deberta-v3-base`,
  when Part 5 starts — decide this explicitly rather than defaulting to the
  larger checkpoint. Still pending — `verify.py` isn't written yet.
- **Deploying to Streamlit Community Cloud requires a GitHub remote.** This
  repo is currently local-only (`git init`, no remote configured).
  Intentionally still not done — creating a public GitHub repo and actually
  deploying only makes sense once Part 6 gives the app something to deploy;
  doing it now would mean pushing/deploying half a pipeline. Flagged here so
  it isn't forgotten as a last step, not done as part of this "deployment
  readiness" pass.

---

## Milestone Tracker

| # | Part | Status | Output |
|---|------|--------|--------|
| 0 | Scaffolding — venv, git init, folder layout, `requirements.txt` | ✅ Complete | Working environment, all imports verified |
| 1 | Ingestion & chunking — LangChain loader + splitter | ✅ Complete | 51 chunked `Document` objects from `paper.pdf` |
| 2 | Embeddings — `all-MiniLM-L6-v2` | ✅ Complete | `(51, 384)` array, verified via cosine similarity |
| 3 | Vector store & retrieval — FAISS + LangChain retriever | ✅ Complete | Verified relevant top-k retrieval on a test query |
| 4 | Generation — Llama 3 via Groq, LangChain RAG chain | ✅ Complete | CLI script: question → grounded answer |
| 5 | Verification — DeBERTa NLI | ⬜ Not started | Per-sentence entailment check vs. source chunk |
| 6 | Streamlit UI — upload, summary, chat, verification badges | ⬜ Not started | Full app, all prior parts wired together |

---

## File Map

```
~/Desktop/ML/Claude/papersummarizer/
├── PROPOSED_WORKFLOW.md   ← architecture doc (Groq/MiniLM swaps applied)
├── PROJECT_STATE.md       ← this file
├── README.md              ← setup instructions + layout
├── requirements.txt       ← pinned, installed & import-verified in venv/
├── .gitignore             ← venv/, __pycache__/, .env, secrets.toml
├── .env.example           ← GROQ_API_KEY placeholder (needed from Part 4)
├── ingest.py              ← Part 1 — done: load_and_chunk(), CHUNK_SIZE=1000/OVERLAP=200
├── embed.py               ← Part 2 — done: embed_chunks(), cosine_similarity()
├── retrieve.py            ← Part 3 — done: build_retriever() (FAISS + LangChain)
├── generate.py            ← Part 4 — done: build_rag_chain() (ChatGroq, LCEL) + safe_invoke() (429 handling)
├── verify.py              ← Part 5 — empty stub
├── app.py                 ← Part 6 — empty stub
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

**Next:**
- Start Part 5: verification (`verify.py`) — DeBERTa NLI entailment check
  using `cross-encoder/nli-deberta-v3-base` (small checkpoint, per the
  Decision Log — not `deberta-large-mnli`). For each generated sentence from
  Part 4, run NLI with the retrieved source chunk as premise and the
  sentence as hypothesis (entailment → verified, contradiction/neutral →
  flagged). Checkpoint: test on a deliberately wrong sentence to confirm it
  actually gets flagged, not just rubber-stamped.
