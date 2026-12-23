import pytest
from langchain_core.documents import Document

import ingest


def load_pages(monkeypatch, *texts):
    pages = [Document(page_content=t, metadata={"page": i}) for i, t in enumerate(texts)]

    class FakeLoader:
        def __init__(self, path):
            pass

        def load(self):
            return pages

    monkeypatch.setattr(ingest, "PyPDFLoader", FakeLoader)
    return [c.page_content for c in ingest.load_and_chunk("unused.pdf")]


@pytest.mark.parametrize(
    "heading", ["References", "BIBLIOGRAPHY", "Acknowledgment", "Acknowledgements", "About the Authors"]
)
def test_everything_from_the_back_matter_heading_on_is_dropped(monkeypatch, heading):
    kept = load_pages(monkeypatch, "Body text.", f"{heading}\n[1] A cited work.", "Author biography.")
    assert kept == ["Body text."]


def test_heading_word_inside_a_line_is_kept(monkeypatch):
    texts = ["We compare against the references listed.", "More body text."]
    assert load_pages(monkeypatch, *texts) == texts
