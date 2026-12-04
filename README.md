# ResearchLens

A research paper summarizer. Upload a PDF and get a summary (Short / Long /
One Page) plus a chat panel for follow-up questions — every generated
sentence is checked against the source text and shown with a
verified/unverified badge.

The whole-paper summary is produced by a BERT model fine-tuned to pick the
most salient sentences (extractive), which Llama 3 then rewrites into
fluent prose (polish). Follow-up chat questions still use FAISS retrieval,
since they're answering arbitrary questions rather than summarizing the
whole document.

**Stack:** LangChain (ingestion + chat retrieval orchestration), a
fine-tuned BERT classifier (`bert-base-uncased`, extractive summary
sentence selection — see `train_bert_summarizer.py`), Sentence-Transformers
(`all-MiniLM-L6-v2` embeddings), FAISS (chat vector store), Llama 3 via Groq
(chat answers + summary polishing), DeBERTa NLI
(`cross-encoder/nli-deberta-v3-base`, hallucination-check verification),
Streamlit (frontend).

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in GROQ_API_KEY — free key at console.groq.com/keys
```

## Train the BERT summarizer (one-time, local)

The app's whole-paper summary needs a fine-tuned checkpoint at
`models/bert_summarizer/` before it will run. Produce it once:

```bash
pip install -r requirements-train.txt   # datasets + rouge-score, training-only
python3 train_bert_summarizer.py        # ~small subset of ccdv/pubmed-summarization, CPU-scaled
```

This downloads a small streamed slice of a scientific-paper summarization
dataset, fine-tunes BERT to classify sentence salience, and saves the
checkpoint that `bert_summarizer.py` loads at inference time. Scoped for
CPU-only local training — see the comments at the top of
`train_bert_summarizer.py` for the specific trade-offs made (small doc
subset, per-sentence rather than joint-document encoding).

## Run

```bash
streamlit run app.py
```

Works without a Groq key too — falls back to showing the BERT-extracted
sentences (for the summary) or the retrieved source passages (for chat)
directly, instead of an AI-generated answer.

## Layout

```
ingest.py                  ← PDF loading + chunking (LangChain)
embed.py                   ← chunk embeddings (Sentence-Transformers)
retrieve.py                ← FAISS index + retriever (chat Q&A)
train_bert_summarizer.py   ← fine-tunes BERT for extractive summary sentence selection (run once, locally)
bert_summarizer.py         ← loads the fine-tuned checkpoint, extracts draft summary sentences
generate.py                ← Llama 3 (Groq): chat RAG chain + summary polish chain
verify.py                  ← DeBERTa NLI verification
app.py                     ← Streamlit UI
```

## Deploying (Streamlit Community Cloud)

1. Push this repo to GitHub.
2. On share.streamlit.io: New app → pick this repo/branch → main file
   `app.py`.
3. Before deploying, open **Advanced settings → Secrets** and add:
   ```
   GROQ_API_KEY = "gsk_..."
   ```
   (`app.py` reads this via `st.secrets`, with the same `.env` fallback
   for local runs.)

Notes:
- The Groq free tier's rate limit is shared across every visitor to the
  deployed app, not per-user — handled gracefully (a friendly message
  instead of a crash if it's ever hit).
- `requirements.txt` pins the CPU build of `torch` so the install doesn't
  pull the multi-GB CUDA build on Streamlit Cloud's host.
