# Part 1 — Ingestion & chunking (LangChain PyPDFLoader + RecursiveCharacterTextSplitter)
import re

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# IEEE-style papers (the guide's stated primary source, alongside Google
# Scholar) put non-summary-worthy back matter — references, acknowledgments,
# "About the Authors" bio blocks — after one of these headings. Dropped here,
# at the shared chunking step, so neither chat retrieval (retrieve.py) nor
# the BERT summarizer (bert_summarizer.py) ever indexes/scores it. Confirmed
# live: left in, it both got picked over real paper content by the BERT
# summarizer, and got retrieved by chat ahead of the actual methodology
# section for a "what is the methodology" question.
_BACK_MATTER_RE = re.compile(
    r"(?im)^\s*(references|bibliography|acknowledge?ments?|about the authors?)\b"
)


def load_and_chunk(pdf_path: str):
    """PDF file path -> list of chunked LangChain Document objects, with
    trailing back matter (references/acknowledgments/author bios) dropped."""
    pages = PyPDFLoader(pdf_path).load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(pages)

    for i, chunk in enumerate(chunks):
        if _BACK_MATTER_RE.search(chunk.page_content):
            return chunks[:i]
    return chunks


if __name__ == "__main__":
    chunks = load_and_chunk("data/paper.pdf")

    print(f"{len(chunks)} chunks\n")

    for i in (0, len(chunks) // 2, len(chunks) - 1):
        chunk = chunks[i]
        print(f"--- chunk {i} (page {chunk.metadata['page']}) ---")
        print(chunk.page_content)
        print()
