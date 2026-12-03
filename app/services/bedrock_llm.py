from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

from openai import OpenAI

from app.core.config import get_settings


@dataclass
class ChatCompletionResult:
    content: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


@dataclass
class StreamChunk:
    text: str = ""
    done: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@lru_cache
def get_openai_bedrock_client() -> OpenAI:
    settings = get_settings()
    api_key = settings.bedrock_api_key or "bedrock"
    return OpenAI(
        api_key=api_key,
        base_url=f"https://bedrock-runtime.{settings.bedrock_region}.amazonaws.com/openai/v1",
    )


def generate_answer(*, system_prompt: str, user_prompt: str) -> ChatCompletionResult:
    settings = get_settings()
    client = get_openai_bedrock_client()

    response = client.chat.completions.create(
        model=settings.bedrock_chat_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=1,
    )

    choice = response.choices[0].message.content or ""
    usage = response.usage
    return ChatCompletionResult(
        content=choice.strip(),
        prompt_tokens=usage.prompt_tokens if usage else None,
        completion_tokens=usage.completion_tokens if usage else None,
        total_tokens=usage.total_tokens if usage else None,
    )


def stream_answer(*, system_prompt: str, user_prompt: str) -> Iterator[StreamChunk]:
    settings = get_settings()
    client = get_openai_bedrock_client()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        stream = client.chat.completions.create(
            model=settings.bedrock_chat_model,
            messages=messages,
            temperature=1,
            stream=True,
            stream_options={"include_usage": True},
        )
    except Exception:
        stream = client.chat.completions.create(
            model=settings.bedrock_chat_model,
            messages=messages,
            temperature=1,
            stream=True,
        )

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    for event in stream:
        if getattr(event, "usage", None):
            prompt_tokens = event.usage.prompt_tokens
            completion_tokens = event.usage.completion_tokens
            total_tokens = event.usage.total_tokens

        if not event.choices:
            continue

        delta = event.choices[0].delta
        text = delta.content or ""
        if text:
            yield StreamChunk(text=text)

    yield StreamChunk(
        done=True,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
