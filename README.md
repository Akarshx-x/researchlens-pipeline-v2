# ResearchLens — Pipeline v2

RAG-based research paper summarizer, built stage by stage. See:
- `PROPOSED_WORKFLOW.md` — architecture and tool choices, stage by stage
- `PROJECT_STATE.md` — build progress, decisions, and session-by-session log (read this first in any new session)

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in GROQ_API_KEY (needed from Part 4 onward)
```

## Layout

```
ingest.py     ← Part 1: PDF loading + chunking
embed.py      ← Part 2: chunk embeddings
retrieve.py   ← Part 3: FAISS index + retriever
generate.py   ← Part 4: Llama 3 (Groq) RAG chain
verify.py     ← Part 5: DeBERTa NLI verification
app.py        ← Part 6: Streamlit UI
data/         ← test paper(s)
```

## Deployment (Streamlit Community Cloud)

Not usable yet — `app.py` (Part 6) doesn't exist. This section documents
what's already in place so the actual deploy step is mechanical once the
app is built.

**Secrets.** `.env` (used by the standalone Part 1–5 scripts) doesn't work
on Streamlit Cloud. `app.py` must read the Groq key via `st.secrets`
instead:
```python
try:
    api_key = st.secrets["GROQ_API_KEY"]
except (KeyError, FileNotFoundError):
    api_key = ""
```
- **Local:** `cp .streamlit/secrets.toml.example .streamlit/secrets.toml`,
  then fill in the real key. Gitignored — never commit it.
- **Cloud:** paste the key into the app's **Settings → Secrets** dashboard
  instead — no file needed there.

**Rate limits.** The Groq free-tier key is 14,400 requests/day and 6,000
tokens/minute (confirmed live via the API, 15 Jul 2026), and that budget is
**shared across every concurrent visitor** once deployed, not per-user.
`generate.py`'s `safe_invoke()` already catches a 429 and returns a friendly
message instead of crashing — reuse it in `app.py` rather than calling
`chain.invoke()` directly.

**Model size.** Part 5's DeBERTa NLI checkpoint should be
`cross-encoder/nli-deberta-v3-base` (small), not
`microsoft/deberta-large-mnli` (~1.5GB) — the latter risks the same RAM-wall
problem that ruled out local Ollama in the first place, on Streamlit Cloud's
~1GB container.

**CPU-only torch.** Already handled — `requirements.txt`'s
`--extra-index-url` pins the CPU build so `pip install torch` doesn't pull
the multi-GB CUDA build on Streamlit Cloud's Linux host.

**GitHub remote.** This repo is local-only so far (no `git remote`).
Streamlit Community Cloud deploys from a GitHub repo, so that's the last
step once Part 6 is functionally complete — not done yet, intentionally.
