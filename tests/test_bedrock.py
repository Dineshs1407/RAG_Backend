import io
import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.services import bedrock_embeddings, bedrock_llm


def _embedding_response(vector: list[float]) -> dict:
    return {"body": io.BytesIO(json.dumps({"embedding": vector}).encode())}


@pytest.fixture
def fake_runtime(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    monkeypatch.setattr(bedrock_embeddings, "get_bedrock_runtime", lambda: client)
    return client


def test_embed_texts_empty_input_returns_empty(fake_runtime: MagicMock) -> None:
    assert bedrock_embeddings.embed_texts([]) == []
    fake_runtime.invoke_model.assert_not_called()


def test_embed_texts_truncates_long_input(fake_runtime: MagicMock) -> None:
    fake_runtime.invoke_model.return_value = _embedding_response([0.1, 0.2])

    vectors = bedrock_embeddings.embed_texts(["x" * 9000])

    assert vectors == [[0.1, 0.2]]
    body = json.loads(fake_runtime.invoke_model.call_args.kwargs["body"])
    assert body == {"inputText": "x" * 8000, "dimensions": 1024, "normalize": True}


def test_embed_texts_replaces_unsupported_dimension(
    fake_runtime: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        bedrock_embeddings,
        "get_settings",
        lambda: SimpleNamespace(
            bedrock_embedding_model="amazon.titan-embed-text-v2:0",
            embedding_dimensions=10247,
        ),
    )
    fake_runtime.invoke_model.return_value = _embedding_response([0.1])

    bedrock_embeddings.embed_texts(["hi"])

    body = json.loads(fake_runtime.invoke_model.call_args.kwargs["body"])
    assert body == {"inputText": "hi", "dimensions": 1024, "normalize": True}


def test_embed_texts_raises_when_embedding_missing(fake_runtime: MagicMock) -> None:
    fake_runtime.invoke_model.return_value = {"body": io.BytesIO(b"{}")}
    with pytest.raises(RuntimeError, match="missing embedding"):
        bedrock_embeddings.embed_texts(["hi"])


def test_embed_query_returns_single_vector(fake_runtime: MagicMock) -> None:
    fake_runtime.invoke_model.return_value = _embedding_response([0.5])
    assert bedrock_embeddings.embed_query("hi") == [0.5]


def test_get_bedrock_runtime_exports_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    created = MagicMock()
    monkeypatch.setattr(bedrock_embeddings.boto3, "client", created)
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "")
    bedrock_embeddings.get_bedrock_runtime.cache_clear()

    bedrock_embeddings.get_bedrock_runtime()

    assert created.call_args.args == ("bedrock-runtime",)
    assert os.environ["AWS_BEARER_TOKEN_BEDROCK"] == "test-bedrock-key"
    bedrock_embeddings.get_bedrock_runtime.cache_clear()


@pytest.fixture
def fake_openai(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    monkeypatch.setattr(bedrock_llm, "get_openai_bedrock_client", lambda: client)
    return client


def test_generate_answer_returns_content_and_usage(fake_openai: MagicMock) -> None:
    fake_openai.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="  Hello  "))],
        usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2, total_tokens=6),
    )

    result = bedrock_llm.generate_answer(system_prompt="sys", user_prompt="usr")

    assert result.content == "Hello"
    assert (result.prompt_tokens, result.completion_tokens, result.total_tokens) == (4, 2, 6)


def test_generate_answer_handles_missing_content_and_usage(fake_openai: MagicMock) -> None:
    fake_openai.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=None))],
        usage=None,
    )

    result = bedrock_llm.generate_answer(system_prompt="sys", user_prompt="usr")

    assert result.content == ""
    assert result.prompt_tokens is None
    assert result.total_tokens is None


def test_stream_answer_yields_text_then_done_with_usage(fake_openai: MagicMock) -> None:
    events = [
        SimpleNamespace(
            usage=None, choices=[SimpleNamespace(delta=SimpleNamespace(content="Hel"))]
        ),
        SimpleNamespace(usage=None, choices=[]),
        SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2, total_tokens=7),
            choices=[SimpleNamespace(delta=SimpleNamespace(content=None))],
        ),
    ]
    fake_openai.chat.completions.create.return_value = iter(events)

    chunks = list(bedrock_llm.stream_answer(system_prompt="sys", user_prompt="usr"))

    assert chunks[0].text == "Hel"
    assert chunks[-1].done is True
    assert (chunks[-1].prompt_tokens, chunks[-1].completion_tokens, chunks[-1].total_tokens) == (
        5,
        2,
        7,
    )


def test_stream_answer_omits_include_usage(fake_openai: MagicMock) -> None:
    fake_openai.chat.completions.create.return_value = iter(
        [SimpleNamespace(usage=None, choices=[])]
    )

    chunks = list(bedrock_llm.stream_answer(system_prompt="sys", user_prompt="usr"))

    assert chunks[-1].done is True
    kwargs = fake_openai.chat.completions.create.call_args.kwargs
    assert "stream_options" not in kwargs
    assert kwargs["stream"] is True


def test_get_openai_bedrock_client_uses_bedrock_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    created = MagicMock()
    monkeypatch.setattr(bedrock_llm, "OpenAI", created)
    bedrock_llm.get_openai_bedrock_client.cache_clear()

    bedrock_llm.get_openai_bedrock_client()

    assert created.call_args.kwargs["base_url"].startswith("https://bedrock-runtime.")
    bedrock_llm.get_openai_bedrock_client.cache_clear()
