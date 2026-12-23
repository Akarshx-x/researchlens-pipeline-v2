import pytest
from langchain_core.messages import AIMessage

import generate


@pytest.fixture(autouse=True)
def default_environment(monkeypatch):
    monkeypatch.delenv("LLM_BACKEND", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)


def test_default_model_uses_low_hidden_reasoning():
    llm = generate.get_llm("dummy-key")
    assert llm.model_name == "openai/gpt-oss-20b"
    assert llm.reasoning_effort == "low"
    assert llm.model_kwargs == {"include_reasoning": False}
    assert llm.max_tokens == generate.MAX_OUTPUT_TOKENS


def test_other_models_get_no_gpt_oss_settings(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "some/other-model")
    llm = generate.get_llm("dummy-key")
    assert llm.model_name == "some/other-model"
    assert llm.reasoning_effort is None
    assert llm.model_kwargs == {}


def test_unknown_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "nope")
    with pytest.raises(ValueError):
        generate.get_llm("dummy-key")


@pytest.mark.parametrize("content, reason", [("", "stop"), ("Half a sent", "length")])
def test_empty_or_cut_off_answers_are_rejected(content, reason):
    message = AIMessage(content=content, response_metadata={"finish_reason": reason})
    with pytest.raises(generate.IncompleteAnswerError):
        generate._answer_parser().invoke(message)


def test_complete_answer_is_returned_without_reasoning():
    message = AIMessage(
        content="The answer.",
        additional_kwargs={"reasoning_content": "private thoughts"},
        response_metadata={"finish_reason": "stop"},
    )
    assert generate._answer_parser().invoke(message) == "The answer."
