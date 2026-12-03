from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from app.db.models import MessageRole


class ChatThreadCreate(BaseModel):
    title: str = Field(default="New chat", max_length=255)


class ChatThreadResponse(BaseModel):
    id: UUID
    knowledge_base_id: UUID
    title: str
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class ChatMessageCreate(BaseModel):
    content: str = Field(min_length=1)


class ChatMessageMetricsResponse(BaseModel):
    model_id: str
    embedding_model: str
    latency_ms: int
    ttft_ms: int | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    retrieved_count: int
    top_score: float | None
    avg_score: float | None
    sources: list | dict | None
    chunking_run_id: UUID | None

    model_config = {"from_attributes": True}


class ChatMessageResponse(BaseModel):
    id: UUID
    thread_id: UUID
    role: MessageRole
    content: str
    created_at: datetime
    metrics: ChatMessageMetricsResponse | None = None

    model_config = {"from_attributes": True}
