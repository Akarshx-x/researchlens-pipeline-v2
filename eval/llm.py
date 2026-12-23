"""LLM access for E2 and E5, through generate.get_llm() and the app's own
chain builders. The backend is chosen on the command line and passed to
get_llm() via LLM_BACKEND / LLM_MODEL."""
import collections
import os
import sys
import time

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

import common

# Same length instruction as the app's polish prompt, applied to raw article text.
ARTICLE_PROMPT = ChatPromptTemplate.from_template(
    """Summarize the research paper below. Do not introduce any facts, numbers,
or claims that aren't in the paper.

{length_instruction}

Paper:
{article}

Summary:"""
)


def add_arguments(p):
    p.add_argument("--backend", choices=["ollama", "groq", "stub", "none"], default="none")
    p.add_argument("--model", help="passed to get_llm() as LLM_MODEL")
    p.add_argument("--allow-groq", action="store_true",
                   help="required for --backend groq: it spends the free daily quota")


class Usage(BaseCallbackHandler):
    def __init__(self):
        self.tokens = {}

    def on_llm_end(self, response, **kwargs):
        message = getattr(response.generations[0][0], "message", None)
        self.tokens = dict(getattr(message, "usage_metadata", None) or {})


class LLM:
    def __init__(self, args):
        self.backend = args.backend
        self.usage = Usage()
        self._window = collections.deque()  # (time, tokens), groq only
        self.requests = 0
        self.remaining_requests = None
        if self.backend == "stub":  # plumbing test only, never touches a network
            self.model = "stub-echo"
            self.llm = RunnableLambda(lambda prompt: " ".join(
                prompt.to_messages()[0].content.split("\n")[-3].split()[:60]))
            return
        if self.backend == "groq" and not args.allow_groq:
            sys.exit("--backend groq needs --allow-groq (spends the free quota)")
        os.environ["LLM_BACKEND"] = self.backend
        if args.model:
            os.environ["LLM_MODEL"] = args.model
        import generate

        if not hasattr(generate, "get_llm"):
            sys.exit("generate.get_llm() does not exist yet (task T1); E2/E4 need it.")
        self.llm = generate.get_llm()
        # The app's chain builders call get_llm(); hand them this instance.
        generate.get_llm = lambda *args, **kwargs: self.llm
        if self.backend == "groq":
            http = self.llm.client._client._client
            http.event_hooks = {**http.event_hooks, "response": [self._read_quota]}
        self.model = getattr(self.llm, "model_name", None) or getattr(self.llm, "model", None)

    def _read_quota(self, response):
        left = response.headers.get("x-ratelimit-remaining-requests")
        if left is not None:
            self.remaining_requests = int(left)

    def settings(self) -> dict:
        return {"backend": self.backend, "model": self.model,
                "num_ctx": getattr(self.llm, "num_ctx", None),
                "temperature": getattr(self.llm, "temperature", None)}

    def polish_chain(self):
        import generate

        if self.backend == "stub":
            return generate.POLISH_PROMPT | self.llm | StrOutputParser()
        return generate.build_polish_chain()

    def article_chain(self):
        import generate

        # Reject empty or cut-off answers exactly as the app's chains do.
        parser = getattr(generate, "_answer_parser", StrOutputParser)
        if self.backend == "stub":
            parser = StrOutputParser
        return ARTICLE_PROMPT | self.llm | parser()

    def _throttle(self, chain_input):
        """Stay under Groq's 8K tokens/min and 10 requests/min."""
        estimate = int(sum(len(str(v).split()) for v in chain_input.values()) * 1.6) + 2100
        while True:
            now = time.time()
            while self._window and now - self._window[0][0] > 60:
                self._window.popleft()
            used = sum(t for _, t in self._window)
            if not self._window or (used + estimate <= 7500 and len(self._window) < 8):
                return
            time.sleep(max(1.0, 60 - (now - self._window[0][0])))

    def invoke(self, chain, chain_input) -> dict:
        """Returns {answer, seconds, tokens}, or {error} when this particular
        input cannot be answered (cut off, or too large). Exits on any other
        backend error; finished rows are kept for the next run. Error text is
        never scored."""
        import generate

        for attempt in range(4):
            if self.backend == "groq":
                self._throttle(chain_input)
            self.usage.tokens = {}
            self.requests += 1
            start = time.perf_counter()
            answer = generate.safe_invoke(chain.with_config(callbacks=[self.usage]), chain_input)
            seconds = time.perf_counter() - start
            if self.backend == "groq":
                self._window.append((time.time(), self.usage.tokens.get("total_tokens", 4000)))
            if not generate.is_error_message(answer):
                return {"answer": answer, "seconds": seconds, "tokens": self.usage.tokens}
            if answer in (getattr(generate, "INCOMPLETE_ANSWER_MESSAGE", None),
                          getattr(generate, "TOO_LARGE_MESSAGE", None)):
                return {"error": answer}
            if answer != getattr(generate, "RATE_LIMIT_MESSAGE", None) or attempt == 3:
                sys.exit(f"LLM backend error, stopping: {answer}")
            time.sleep(65)


def truncate_words_by_tokens(text: str, limit: int) -> tuple:
    """Cut text to `limit` BERT wordpieces (a stand-in for the LLM's tokenizer,
    which usually needs fewer tokens). Returns (text, was_cut)."""
    from bert_summarizer import get_model_and_tokenizer

    _, tokenizer = get_model_and_tokenizer()
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        verbose=False)["offset_mapping"]
    if len(offsets) <= limit:
        return text, False
    return text[:offsets[limit - 1][1]], True
