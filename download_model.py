"""Download the fine-tuned BERT checkpoint from the GitHub Release into
models/bert_summarizer/ and check each file's SHA-256. Standard library only."""

import hashlib
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://github.com/Akarshx-x/researchlens-pipeline-v2/releases/download/v1.0/"
TARGET = Path(__file__).resolve().parent / "models" / "bert_summarizer"
FILES = {
    "config.json": "e5932c1b7fb07451ad2831e8f0bf0cde8723f54c95c24fe14eb07c44eb836099",
    "model.safetensors": "268e84f02c2745ae94661d3344a1945a15139f201356fe0e4f7b1fe437833233",
    "tokenizer.json": "41b9d12a4c559e4098f30173bc0f76d092c43d7b1f873e7027da45a256f30f87",
    "tokenizer_config.json": "e1c2a61a99bda00f6c55303a210b30e2f92dcf8b555e215812e2eb583e177ffd",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = TARGET / name
        if path.exists() and sha256(path) == expected:
            print(f"{name}: already present")
            continue
        print(f"{name}: downloading")
        partial = path.parent / (name + ".part")
        urllib.request.urlretrieve(BASE_URL + name, partial)
        if sha256(partial) != expected:
            partial.unlink()
            sys.exit(f"{name}: SHA-256 mismatch, download removed")
        partial.replace(path)
    print(f"Checkpoint ready in {TARGET}")


if __name__ == "__main__":
    main()
