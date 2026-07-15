# ResearchLens — Pipeline v2 (Proposed Workflow)

**Status:** Drafted 13 Jul 2026 — awaiting guide sign-off. Do not begin
implementation until approved.

**Revised 15 Jul 2026:** Embeddings and generation hosting updated after two
deployment concerns (see Stages 2 and 5 below, and the Decision Log in
`PROJECT_STATE.md`). Both changes swap the *specific model/hosting* within an
already-named tool family — no tool in the brief table below has changed.

## The brief, as given

| Component    | Tool                |
|--------------|----------------------|
| LLM          | Llama 3              |
| Embeddings   | Sentence Transformers|
| Vector DB    | FAISS                |
| Retrieval    | LangChain            |
| Verification | DeBERTa NLI          |
| Frontend     | Streamlit            |
| Language     | Python               |

## Why we're redoing this

The rejected version (SciBERT embeddings, K-Means clustering, a custom
PyTorch salience classifier, raw NumPy cosine retrieval, Gemini for polish)
works, but almost none of it is the stack above — it's a parallel system
we built ourselves instead of the one we were assigned. That reads as a
generic full-stack ML project, not a demonstration of the specified RAG
toolchain. This document maps every pipeline stage to exactly one named
tool, with the reasoning for each choice, so there's something concrete for
our guide to approve (or correct) before we touch code again.

## Pipeline v2, top to bottom

```
PDF ─► LangChain loader + splitter ─► Sentence-Transformers embeddings
    ─► FAISS index ─► LangChain retriever ─► Llama 3 (generation)
    ─► DeBERTa NLI (verification pass) ─► Streamlit UI
```

## Stage by stage

### 1. Ingestion & chunking — LangChain (`PyPDFLoader` + `RecursiveCharacterTextSplitter`)
**What it does:** Loads the PDF into `Document` objects (text + page
metadata) and splits them into overlapping chunks sized for embedding.
**Why this tool:** Keeps ingestion inside the same framework as retrieval
and generation, so the pipeline is one composable chain instead of custom
glue code (our old `pdfplumber` + regex cascade) feeding into a separate
framework later. Chunk overlap also preserves context across chunk
boundaries, which a naive sentence-split doesn't guarantee.

### 2. Embeddings — Sentence-Transformers (`all-MiniLM-L6-v2`)
**What it does:** Converts each chunk into a dense vector for similarity
search.
**Why this tool:** Sentence-Transformers models are trained with a
siamese/contrastive objective specifically so cosine distance between two
embeddings tracks semantic similarity. That's exactly what retrieval
depends on — and it's the gap our own README admitted: SciBERT's raw
`[CLS]` embeddings aren't trained for this and retrieve poorly against
short natural-language queries.

**Revised:** the original draft picked `allenai-specter` for its
scientific-paper domain fit, but SPECTER is trained on document-level
similarity — matching one paper's title+abstract to another's citation
graph. This pipeline does chunk-level retrieval: a short user question
against individual passage-sized chunks, a different granularity than
SPECTER was trained for. `all-MiniLM-L6-v2` is trained directly on
sentence/passage-pair retrieval, is ~80MB (vs. a full BERT-sized model),
and stays well inside Streamlit Community Cloud's RAM limits. Still a
Sentence-Transformers model, so no deviation from the brief.

### 3. Vector store — FAISS
**What it does:** Indexes all chunk embeddings for fast nearest-neighbor
search at query time.
**Why this tool:** It's a real, benchmarked vector index (Meta), and it's
a native LangChain vectorstore — `FAISS.from_documents(...)` plus
`.as_retriever()` replaces our old hand-rolled NumPy cosine-similarity loop
with the standard tool for this job, and removes a whole category of
"did we implement top-k correctly" bugs.

### 4. Retrieval orchestration — LangChain (retriever + chain)
**What it does:** Embeds the incoming query, pulls the top-k chunks from
FAISS, and assembles them into a prompt for the LLM.
**Why this tool:** This is the piece our guide is actually checking for —
not that retrieval happens, but that it happens through the named
framework instead of being reimplemented by hand. `RetrievalQA` (or the
newer LCEL retrieval chain) turns "embed query → search → build prompt →
call LLM" into one declared chain instead of four separate scripts talking
to each other.

### 5. Generation — Llama 3 (via Groq API)
**What it does:** Generates the abstractive summary / chat answer from the
retrieved chunks.
**Why this tool:** It's the named LLM. Wired in through LangChain's
`ChatGroq` wrapper, it drops straight into the retrieval chain from stage 4.

**Revised:** the original draft defaulted to local Ollama (open-weight, no
API quota, removes the Gemini 20-req/day failure mode we already hit) with
Groq as a fallback for underpowered laptops. That default breaks the actual
deployment target: Streamlit Community Cloud containers have ~1GB RAM, can't
run the Ollama daemon at all, and Llama 3 8B's weights (~4.7GB even
quantized) can't fit regardless. Groq is now the default — it serves Llama 3
over an API, so the container never loads model weights, which solves both
problems at once. Trade-off: needs a free Groq API key (`st.secrets` on
Streamlit Cloud, `.env` locally) and its free tier has rate limits, but
that's a manageable constraint rather than a hard OOM crash. Local Ollama
remains available as an optional dev-only backend behind the same LangChain
interface, not the deploy path.

### 6. Verification — DeBERTa NLI (`cross-encoder/nli-deberta-v3-base` or `microsoft/deberta-large-mnli`)
**What it does:** For each generated sentence, runs NLI with the retrieved
source chunk as premise and the generated sentence as hypothesis.
Entailment → keep as verified; contradiction/neutral → flag or drop.
**Why this tool:** This is new — nothing in the old pipeline checked
whether the LLM's output was actually supported by the source text. Adding
an explicit hallucination guard turns "trust the LLM" into "verify the
LLM," which is also a more defensible thing to put in the project report
than plain extractive summarization was.

### 7. Frontend — Streamlit
**What it does:** Unchanged — file upload, summary display, chat panel.
**Why this tool:** Already matches the brief. The one addition is
surfacing stage 6's output directly: a verified/unverified badge per
summary sentence, so the NLI pass is visible to a user, not just internal.

## What's coming out, and why

| Old component | Status | Reason |
|---|---|---|
| SciBERT `[CLS]`/mean-pooled embeddings | Replaced by Sentence-Transformers | Not contrastively trained for similarity search — the exact gap our own README flagged |
| K-Means clustering + extractive selection | Removed | Extractive sentence-picking never calls an LLM at all, which defeats the point of the assignment |
| Custom PyTorch MLP self-supervised classifier | Removed | Self-contained side-system outside the named stack — most likely source of the "full-stack project" complaint |
| Manual NumPy cosine top-3 | Replaced by FAISS | Ad hoc, not a real vector DB |
| Gemini REST calls | Replaced by Llama 3 | External API dependency + the 20 req/day quota wall we already hit; open-weight model matches the brief and removes both problems |
| Hand-rolled retrieve → prompt → generate glue | Replaced by a LangChain chain | The framework itself is what's being evaluated |
| *(nothing)* | **Added:** DeBERTa NLI verification | Wasn't present before — new hallucination-guard stage |

## Build order (after approval)

1. **Ingestion + embeddings** — LangChain loader/splitter, Sentence-Transformers embedding function, sanity-check chunk quality on `paper.pdf`
2. **Vector store + retrieval** — FAISS index, LangChain retriever, confirm retrieved chunks are actually relevant before wiring in generation
3. **Generation** — Llama 3 via Groq, wired into the LangChain chain, end-to-end summary + chat
4. **Verification** — DeBERTa NLI pass over generated output, surfaced as pass/fail per sentence
5. **UI integration** — Streamlit wiring for the verification badges, remove dead UI from the old classifier panel
6. **Report/presentation update** — bring `deliverables/` in line with the new pipeline before the next review

## Approval checklist

- [ ] Every stage maps to exactly one tool from the brief — no unnamed tools carrying core logic
- [ ] Guide confirms Llama 3 via Groq (hosted API) is acceptable given Streamlit Community Cloud's ~1GB RAM limit (vs. local Ollama, kept as dev-only fallback)
- [ ] Guide confirms verification scope: per-sentence badge vs. a single document-level accept/reject
- [ ] Old components (K-Means, PyTorch classifier, Gemini) are explicitly approved for removal, not just silently dropped

**Guide sign-off:** ______________________  **Date:** ______________
