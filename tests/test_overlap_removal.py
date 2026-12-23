from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from bert_summarizer import _join_without_overlap
from ingest import CHUNK_OVERLAP, CHUNK_SIZE


def doc(text, page=0):
    return Document(page_content=text, metadata={"page": page})


def test_splitter_overlap_appears_only_once():
    text = "\n".join(
        f"Line {i} of the page, where sentence {i} ends. And sentence {i}b starts"
        for i in range(60)
    )
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents([doc(text)])

    assert len(chunks) > 2
    assert sum(len(c.page_content) for c in chunks) > len(text)  # they do overlap
    assert _join_without_overlap(chunks) == text


def test_chunks_from_different_pages_are_not_merged():
    repeated = "Proceedings of the Example Conference"
    joined = _join_without_overlap(
        [doc(f"End of page one. {repeated}", 0), doc(f"{repeated} continues here.", 1)]
    )
    assert joined.count(repeated) == 2


def test_partial_word_match_is_not_treated_as_overlap():
    first, second = "The method is uncharacteristically", "characteristically slow."
    assert _join_without_overlap([doc(first), doc(second)]) == f"{first}\n{second}"


def test_no_chunks():
    assert _join_without_overlap([]) == ""
