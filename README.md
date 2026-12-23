# ResearchLens: A Research Paper Summarizer with Sentence-Level Verification

Upload a research paper as a PDF and get a summary (Short, Long or One Page),
two focused views (Methodology, Title & Key Features) and a chat panel. Every
generated sentence is compared with source sentences by a natural language
inference (NLI) model and shown with a verified or flagged badge.

> **The badges are not reliable on whole papers.** In the test described below,
> verifier precision was 0.84 with about 10 source sentences and 0.47 with 300.
> "Verified" means only that the model found a source sentence it thinks
> supports the claim. It does not mean the claim is correct. Use the matched
> source sentence as a pointer to read, and check the paper.

![Architecture](docs/architecture.png)

- **Summary:** a `bert-base-uncased` model fine-tuned to score sentences picks
  the top 4, 10 or 18, and `openai/gpt-oss-20b` (hosted by Groq) rewrites the
  draft.
- **Views and chat:** `all-MiniLM-L6-v2` embeddings and FAISS retrieve three
  chunks, and the same LLM answers from them.
- **Verification:** `cross-encoder/nli-deberta-v3-base` tests each generated
  sentence against single source sentences.
- **Interface and orchestration:** Streamlit and LangChain.

The first version used Llama 3 on Groq. Groq retired that model, so the project
now uses `openai/gpt-oss-20b`.

Documents: [project report](docs/ResearchLens_Report.pdf),
[paper](docs/ResearchLens_Paper.pdf).

## Setup

Tested with Python 3.13 on macOS (Apple M4).

```bash
git clone https://github.com/Akarshx-x/researchlens-pipeline-v2.git
cd researchlens-pipeline-v2
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 download_model.py   # fine-tuned checkpoint, about 420 MB
cp .env.example .env        # then fill in GROQ_API_KEY (console.groq.com/keys)
streamlit run app.py
```

The NLI and embedding models are downloaded from Hugging Face on first use.
Without a Groq key the app shows the extracted sentences (summary) or the
retrieved passages (chat) instead of generated text. The Groq free tier has
request and token limits.

The checkpoint is attached to the
[v1.0 release](https://github.com/Akarshx-x/researchlens-pipeline-v2/releases/tag/v1.0)
with its SHA-256; `download_model.py` checks it. A fresh Streamlit Community
Cloud deployment does not include the checkpoint, so hosting there is not set up.

## Training

```bash
pip install -r requirements-train.txt
python3 train_bert_summarizer.py
```

The script uses a small streamed sample from `ccdv/pubmed-summarization` and
`ccdv/arxiv-summarization` (400 training and 50 validation documents, first 40
sentences each, 2 epochs). It overwrites `models/bert_summarizer/`. No training
log was saved for the released checkpoint.

## Results

All values are from [`eval/results/RESULTS.md`](eval/results/RESULTS.md).

### Extractive quality (100 test documents per dataset, 200-word budget, ROUGE F1)

| System | PubMed R-1 / R-2 / R-L | arXiv R-1 / R-2 / R-L |
|---|---|---|
| Lead | 0.364 / 0.128 / 0.204 | 0.359 / 0.097 / 0.183 |
| TextRank | 0.407 / 0.157 / 0.229 | 0.393 / 0.130 / 0.204 |
| Fine-tuned BERT | 0.412 / 0.144 / 0.221 | 0.435 / 0.147 / 0.218 |
| Greedy oracle (reference, shorter output) | 0.515 / 0.292 / 0.337 | 0.527 / 0.267 / 0.298 |

- On arXiv, BERT is above Lead and TextRank on all three metrics (95% paired
  bootstrap intervals exclude zero).
- On PubMed, BERT is clearly above Lead on ROUGE-1 only. There is no clear
  difference from TextRank, whose ROUGE-2 and ROUGE-L means are higher.
- A small end-to-end pilot (10 PubMed and 9 arXiv documents) does not show that
  extract-then-rewrite beats giving the article to the LLM: on PubMed, LLM-only
  scored higher on ROUGE-1 and ROUGE-L.

ROUGE measures word overlap with the abstract, not quality or truth.

### Verifier (282 SciFact dev claims)

| Source sentences per claim | Precision | Recall | F1 |
|---|---|---|---|
| Cited abstracts only (about 10) | 0.836 | 0.521 | 0.642 |
| 50 | 0.541 | 0.735 | 0.623 |
| 150 | 0.475 | 0.812 | 0.599 |
| 300 | 0.472 | 0.863 | 0.610 |

The added sentences are distractors from other abstracts. At 300 sentences the
verifier accepted 71% of claims with no evidence and 64% of contradicted claims.
The app checks a summary against the whole paper, and the median test document
had 96 (PubMed) or 246 (arXiv) sentences. SciFact claims are human-written, not
LLM output.

## Limitations

- Verification compares one source sentence at a time and does not prove truth.
- Tables, citations and headings can be read as sentences and matched as sources.
- Views and chat see only the retrieved chunks and can misattribute related work.
- Training is small, on the first 40 sentences of each document.
- Human evaluation and retrieval accuracy were not measured.

## Tests and evaluation

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

Evaluation commands are in [`eval/README.md`](eval/README.md). They also need
`requirements-train.txt` plus `matplotlib`, `networkx`, `pyarrow` and
`playwright`. Datasets and per-document outputs are not committed.

## Layout

```
app.py                    Streamlit UI
ingest.py                 PDF loading and chunking
bert_summarizer.py        sentence scoring with the fine-tuned checkpoint
train_bert_summarizer.py  fine-tuning
embed.py, retrieve.py     embeddings, FAISS retriever
generate.py               LLM chains (Groq)
verify.py                 NLI verification
download_model.py         fetches the checkpoint
tests/, eval/, docs/      tests, evaluation, report and paper
```

## Author

Akarsh Srivastava
