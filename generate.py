# Part 4 — Generation (Llama 3 via Groq, LangChain RAG chain)
from dotenv import load_dotenv

load_dotenv()

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq

from ingest import load_and_chunk
from retrieve import build_retriever

MODEL_NAME = "llama-3.1-8b-instant"

PROMPT = ChatPromptTemplate.from_template(
    """Answer the question using only the context below. If the context
doesn't contain the answer, say you don't know.

Context:
{context}

Question: {question}

Answer:"""
)


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(retriever):
    """LangChain retriever -> a runnable chain: question in, grounded answer out."""
    llm = ChatGroq(model=MODEL_NAME, temperature=0)
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )


if __name__ == "__main__":
    chunks = load_and_chunk("data/paper.pdf")
    retriever = build_retriever(chunks)
    chain = build_rag_chain(retriever)

    question = "What is the total system latency of the pipeline, and what dominates it?"
    answer = chain.invoke(question)

    print(f"question: {question}\n")
    print(f"answer:\n{answer}")
