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
