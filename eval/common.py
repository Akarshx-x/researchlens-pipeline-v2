"""Shared helpers for the evaluation harness. Importing this module puts the
project root on sys.path and makes it the working directory, because the
pipeline loads its checkpoint from a relative path."""
import ast
import datetime
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
DATA_DIR = EVAL_DIR / "data"
RESULTS_DIR = EVAL_DIR / "results"
FIGURES_DIR = ROOT / "deliverables" / "figures"
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SEED = 42
BOOTSTRAP_N = 10000
CHECKPOINT = ROOT / "models" / "bert_summarizer" / "model.safetensors"

DATASETS = {
    "pubmed": ("ccdv/pubmed-summarization", "6b30a2cae59b11ed77cb19959bffccbbd18e1106"),
    "arxiv": ("ccdv/arxiv-summarization", "240aaf1a969b3f8cd0ade6986bfad0cd730ee288"),
}
TEST_FILE = "section/test-00000-of-00001.parquet"  # the config training used
SAMPLING_RULE = (
    f"test split, rows permuted with numpy default_rng({SEED}); arXiv row 0 excluded; "
    "rows with fewer than 2 sentences or an empty abstract skipped; first n kept"
)
NLI_MODEL_NOTE = "cross-encoder/nli-deberta-v3-base"


# ---------------------------------------------------------------- hashes/meta

def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_hashes(*eval_scripts) -> dict:
    files = sorted(ROOT.glob("*.py")) + [EVAL_DIR / "common.py"]
    files += [EVAL_DIR / s for s in eval_scripts]
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in files}
    if CHECKPOINT.exists():
        hashes["models/bert_summarizer/model.safetensors"] = sha256(CHECKPOINT)
    return hashes


def combined_hash(hashes: dict) -> str:
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:12]


def make_meta(hashes: dict, **extra) -> dict:
    import torch
    import transformers

    return {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "code_hashes": hashes,
        "code_hash": combined_hash(hashes),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "seed": SEED,
        **extra,
    }


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


# ---------------------------------------------------------------- resumable rows

class Rows:
    """One JSONL row per (document, system). Rows written by different code are
    refused, so one results file never mixes two versions of the pipeline."""

    def __init__(self, path: Path, code: str, keys: tuple, fresh: bool = False):
        self.path, self.code, self.keys = path, code, keys
        path.parent.mkdir(parents=True, exist_ok=True)
        if fresh and path.exists():
            path.unlink()
        self.rows = read_jsonl(path)
        stale = {r["code"] for r in self.rows} - {code}
        if stale:
            sys.exit(f"{path} holds rows from other code ({stale}, now {code}). "
                     "Rerun with --fresh to discard them.")
        self.done = {self._key(r) for r in self.rows}

    def _key(self, row):
        return tuple(row[k] for k in self.keys)

    def has(self, *key) -> bool:
        return tuple(key) in self.done

    def add(self, row: dict) -> None:
        row = {**row, "code": self.code}
        with open(self.path, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.rows.append(row)
        self.done.add(self._key(row))


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().split("\n"):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                sys.exit(f"{path} has a truncated line (interrupted write); delete that line.")
    return rows


# ---------------------------------------------------------------- documents

def load_docs(name: str, n: int) -> list:
    """First n eligible documents of the fixed sample. A smaller n is always a
    prefix of a larger one, so E2 uses the first documents of E1."""
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from verify import split_sentences

    repo, revision = DATASETS[name]
    table = pq.read_table(hf_hub_download(repo, TEST_FILE, repo_type="dataset", revision=revision),
                          columns=["article", "abstract"])
    docs = []
    for index in np.random.default_rng(SEED).permutation(table.num_rows):
        index = int(index)
        if name == "arxiv" and index == 0:
            continue
        article = table["article"][index].as_py()
        abstract = table["abstract"][index].as_py()
        if not abstract.strip() or len(split_sentences(article)) < 2:
            continue
        docs.append({
            "dataset": name, "index": index, "article": article, "abstract": abstract,
            "sha256": hashlib.sha256(article.encode()).hexdigest(),
        })
        if len(docs) == n:
            break
    return docs


# ---------------------------------------------------------------- devices

def pick_device(requested: str, results_dir: Path = RESULTS_DIR) -> str:
    """'auto' means MPS only if check_device.py found identical decisions on
    this checkpoint; otherwise CPU."""
    if requested != "auto":
        return requested
    path = results_dir / "device_check.json"
    if not path.exists():
        path = RESULTS_DIR / "device_check.json"
    if path.exists():
        check = json.loads(path.read_text())
        if check["passed"] and check["checkpoint_sha256"] == sha256(CHECKPOINT):
            return "mps"
    return "cpu"


class _ToDevice:
    """Wraps the BERT tokenizer so its tensors land on the model's device,
    which lets the unchanged score_sentences() run on MPS."""

    def __init__(self, tokenizer, device):
        self.tokenizer, self.device = tokenizer, device

    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs).to(self.device)

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)


def set_bert_device(device: str) -> None:
    import bert_summarizer

    model, tokenizer = bert_summarizer.get_model_and_tokenizer()
    model.to(device)
    if isinstance(tokenizer, _ToDevice):
        tokenizer = tokenizer.tokenizer
    bert_summarizer._tokenizer = _ToDevice(tokenizer, device)


def set_nli_device(device: str) -> None:
    # CrossEncoder picks MPS by itself on a Mac, so always set it explicitly.
    import verify

    verify.get_model().to(device)


def memoise_nli() -> None:
    """Cache model.predict per (premise, hypothesis) pair inside this process.
    verify_sentence() itself is unchanged; a pair seen before (the distractor
    sets are nested) is not scored again."""
    import numpy as np
    import verify

    model = verify.get_model()
    original, cache = model.predict, {}

    def predict(pairs, **kwargs):
        new = list(dict.fromkeys(p for p in pairs if p not in cache))
        if new:
            cache.update(zip(new, original(new, show_progress_bar=False, **kwargs)))
        return np.stack([cache[p] for p in pairs])

    model.predict = predict


def score_in_batches(sentences: list, batch: int = 64) -> list:
    """score_sentences() pads one batch to its longest member and masks the
    padding, so slicing changes memory use, not the scores."""
    from bert_summarizer import score_sentences

    scores = []
    for i in range(0, len(sentences), batch):
        part = score_sentences(sentences[i:i + batch])
        scores.extend(part if isinstance(part, list) else [part])
    return scores


# ---------------------------------------------------------------- app settings

def summary_lengths() -> dict:
    """SUMMARY_LENGTHS read from app.py's source; importing app.py would start
    the Streamlit script."""
    tree = ast.parse((ROOT / "app.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "SUMMARY_LENGTHS" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise RuntimeError("SUMMARY_LENGTHS not found in app.py")


# ---------------------------------------------------------------- metrics

_scorer = None


def rouge(summary: str, reference: str) -> dict:
    global _scorer
    if _scorer is None:
        from rouge_score import rouge_scorer

        _scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    return {k: v.fmeasure for k, v in _scorer.score(reference, summary).items()}


def bootstrap(values, n: int = BOOTSTRAP_N) -> dict:
    """Mean and 95% percentile interval over documents. For a paired test pass
    the per-document differences."""
    import numpy as np

    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(SEED)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(v))}
