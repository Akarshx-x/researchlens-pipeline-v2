# Part 4 — Generation (gpt-oss-20b via Groq, LangChain RAG chain)
import os

from dotenv import load_dotenv

load_dotenv()

from groq import (
    APIStatusError,
    AuthenticationError,
    GroqError,
    NotFoundError,
    RateLimitError,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_groq import ChatGroq

from ingest import load_and_chunk
from retrieve import build_retriever

DEFAULT_BACKEND = "groq"
MODEL_NAME = "openai/gpt-oss-20b"  # default; override with LLM_MODEL

# gpt-oss is a reasoning model and its reasoning tokens count against this
# limit. Groq's free tier allows 8,000 tokens/min, so prompt + this value has
# to stay well below that.
MAX_OUTPUT_TOKENS = 2048

PROMPT = ChatPromptTemplate.from_template(
    """Answer the question using only the context below. If the context
doesn't contain the answer, say you don't know.

Context:
{context}

Question: {question}

Answer:"""
)


POLISH_PROMPT = ChatPromptTemplate.from_template(
    """The sentences below were extracted automatically from a research paper
by a BERT-based summarization model. Rewrite them into a single, fluent,
well-organized summary. Do not introduce any facts, numbers, or claims that
aren't already present in the extracted sentences below.

{length_instruction}

Extracted sentences:
{draft}

Write prose, headings or bullet points, never tables.

Polished summary:"""
)


FOCUS_PROMPT = ChatPromptTemplate.from_template(
    """Answer using only the context below, which was retrieved from a
research paper. {instruction}
If the context doesn't contain enough information to do this, say so
plainly instead of guessing. Do not use tables.

Context:
{context}

Answer:"""
)


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def get_model_name() -> str:
    """The model in use, for get_llm() and for the UI's captions."""
    return os.getenv("LLM_MODEL") or MODEL_NAME


def get_llm(groq_api_key: str | None = None):
    """The one place the LLM is constructed. LLM_BACKEND selects the provider
    (only "groq" so far) and LLM_MODEL the model."""
    backend = os.getenv("LLM_BACKEND") or DEFAULT_BACKEND
    if backend != "groq":
        raise ValueError(f"Unsupported LLM_BACKEND {backend!r}; supported: 'groq'.")

    model = get_model_name()
    llm_kwargs = {"model": model, "temperature": 0, "max_tokens": MAX_OUTPUT_TOKENS}
    if model.startswith("openai/gpt-oss"):
        # Keep reasoning short and leave it out of the response altogether, so
        # it can never reach the UI or the verifier.
        llm_kwargs["reasoning_effort"] = "low"
        llm_kwargs["model_kwargs"] = {"include_reasoning": False}
    if groq_api_key:
        llm_kwargs["groq_api_key"] = groq_api_key
    return ChatGroq(**llm_kwargs)


class IncompleteAnswerError(Exception):
    """The model returned no text, or ran out of output tokens part way."""


def _require_complete(message):
    if (
        message.response_metadata.get("finish_reason") == "length"
        or not str(message.content).strip()
    ):
        raise IncompleteAnswerError
    return message


def _answer_parser():
    """LLM message -> answer text, rejecting empty or cut-off answers."""
    return RunnableLambda(_require_complete) | StrOutputParser()


def build_focus_chain(groq_api_key: str | None = None):
    """Retrieved passages + a fixed instruction -> a runnable chain for a
    specific "view" of the paper (Methodology, Title & Key Features, ...).
    Distinct from build_rag_chain (open-ended chat Q&A) and
    build_polish_chain (rewrites the whole-document BERT extractive draft):
    this one answers a UI-selected instruction grounded only in passages
    retrieved for a view-specific query — see app.py's VIEW_OPTIONS."""
    llm = get_llm(groq_api_key)

    return FOCUS_PROMPT | llm | _answer_parser()


def build_polish_chain(groq_api_key: str | None = None):
    """Draft extractive summary (from bert_summarizer.py) -> a runnable
    chain that asks the LLM to rewrite it fluently. This replaces the old
    FAISS-retrieval-driven summary chain; build_rag_chain() below is
    unchanged and still backs the chat Q&A panel, which still needs
    retrieval to answer arbitrary follow-up questions."""
    llm = get_llm(groq_api_key)

    return POLISH_PROMPT | llm | _answer_parser()


def build_rag_chain(retriever, groq_api_key: str | None = None):
    """LangChain retriever -> a runnable chain: question in, grounded answer out.

    groq_api_key is optional so callers can pass one explicitly (e.g. Part 6's
    Streamlit app reading st.secrets) instead of relying on the GROQ_API_KEY
    env var, which only exists for local/CLI use via .env.
    """
    llm = get_llm(groq_api_key)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | _answer_parser()
    )


RATE_LIMIT_MESSAGE = (
    "Groq's free-tier rate limit was hit (too many requests/tokens in a short "
    "window). Please wait a moment and try again."
)

AUTH_ERROR_MESSAGE = (
    "Groq rejected the API key (invalid, revoked, or expired). Check the key "
    "in your .env / secrets.toml, or generate a new one at "
    "console.groq.com/keys."
)

GROQ_UNAVAILABLE_MESSAGE = (
    "Couldn't reach Groq's API right now. Please try again in a moment."
)

MODEL_UNAVAILABLE_MESSAGE = (
    "The configured model isn't available on Groq (it may have been retired "
    "or misspelled). Set LLM_MODEL to a current model from "
    "console.groq.com/docs/models."
)

TOO_LARGE_MESSAGE = (
    "This request is too large for Groq's free-tier tokens-per-minute limit. "
    "Try a shorter summary length."
)

INCOMPLETE_ANSWER_MESSAGE = (
    "The model returned an empty or cut-off answer. Please try a shorter "
    "summary or a narrower question."
)


def safe_invoke(chain, chain_input) -> str:
    """Run the chain, turning known Groq failures into a friendly message
    instead of a crash — confirmed live that an unhandled Groq exception
    otherwise surfaces as a raw Python traceback (with local file paths) in
    the Streamlit UI, which is what this guards against.

    chain_input is whatever the chain's first step expects — a bare question
    string for build_rag_chain()'s retriever-driven chains, or a
    {"context": ..., "question": ...} dict for a hand-assembled context (see
    app.py's summary generation, which forces the paper's first chunk into
    context alongside whatever the retriever finds).

    Deployment note: once this app is live, the Groq API key's free-tier
    limits (for openai/gpt-oss-20b: 8,000 tokens/min and 100 requests/day) are
    shared across every concurrent user, not per-visitor, so hitting this path
    is more likely under real traffic than during solo local testing.
    """
    try:
        return chain.invoke(chain_input)
    except RateLimitError:
        return RATE_LIMIT_MESSAGE
    except AuthenticationError:
        return AUTH_ERROR_MESSAGE
    except NotFoundError:
        return MODEL_UNAVAILABLE_MESSAGE
    except APIStatusError as e:
        if e.status_code == 413:
            return TOO_LARGE_MESSAGE
        if "model_decommissioned" in str(e.body):
            return MODEL_UNAVAILABLE_MESSAGE
        return GROQ_UNAVAILABLE_MESSAGE
    except IncompleteAnswerError:
        return INCOMPLETE_ANSWER_MESSAGE
    except GroqError:
        # Base class for every other Groq failure (network issues, 5xx, bad
        # request, etc.) — deliberately after the two specific excepts above
        # so those get their own more useful message first.
        return GROQ_UNAVAILABLE_MESSAGE


ERROR_MESSAGES = {
    RATE_LIMIT_MESSAGE,
    AUTH_ERROR_MESSAGE,
    GROQ_UNAVAILABLE_MESSAGE,
    MODEL_UNAVAILABLE_MESSAGE,
    TOO_LARGE_MESSAGE,
    INCOMPLETE_ANSWER_MESSAGE,
}


def is_error_message(answer: str) -> bool:
    """True if safe_invoke() returned one of its own fallback strings rather
    than a real generated answer — callers should skip NLI verification and
    render as an error, not a claim to fact-check (confirmed live: without
    this check, an auth-error message got fed through the verifier and shown
    with a nonsensical "N/N sentences verified" badge)."""
    return answer in ERROR_MESSAGES


if __name__ == "__main__":
    chunks = load_and_chunk("data/paper.pdf")
    retriever = build_retriever(chunks)
    chain = build_rag_chain(retriever)

    question = "What is the total system latency of the pipeline, and what dominates it?"
    answer = safe_invoke(chain, question)

    print(f"question: {question}\n")
    print(f"answer:\n{answer}")
