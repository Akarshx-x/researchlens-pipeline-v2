import groq
import httpx
import pytest

import generate

REQUEST = httpx.Request("POST", "https://example.invalid")


class FailingChain:
    def __init__(self, error):
        self.error = error

    def invoke(self, chain_input):
        raise self.error


def status_error(cls, status):
    return cls("failed", response=httpx.Response(status, request=REQUEST), body=None)


@pytest.mark.parametrize(
    "error, message",
    [
        (status_error(groq.RateLimitError, 429), generate.RATE_LIMIT_MESSAGE),
        (status_error(groq.AuthenticationError, 401), generate.AUTH_ERROR_MESSAGE),
        (status_error(groq.NotFoundError, 404), generate.MODEL_UNAVAILABLE_MESSAGE),
        (status_error(groq.APIStatusError, 413), generate.TOO_LARGE_MESSAGE),
        (status_error(groq.InternalServerError, 500), generate.GROQ_UNAVAILABLE_MESSAGE),
        (generate.IncompleteAnswerError(), generate.INCOMPLETE_ANSWER_MESSAGE),
        (groq.APIConnectionError(request=REQUEST), generate.GROQ_UNAVAILABLE_MESSAGE),
    ],
)
def test_groq_failures_become_recognised_messages(error, message):
    answer = generate.safe_invoke(FailingChain(error), "question")
    assert answer == message
    assert generate.is_error_message(answer)


def test_a_real_answer_is_not_an_error_message():
    assert not generate.is_error_message("The paper describes a clustering method.")


def test_retired_model_is_reported_as_unavailable():
    error = groq.BadRequestError(
        "failed",
        response=httpx.Response(400, request=REQUEST),
        body={"error": {"code": "model_decommissioned"}},
    )
    answer = generate.safe_invoke(FailingChain(error), "question")
    assert answer == generate.MODEL_UNAVAILABLE_MESSAGE
