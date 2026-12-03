from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class KnowledgeBaseCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    description: str = Field(min_length=1)


class KnowledgeBaseResponse(BaseModel):
    id: UUID
    name: str
    description: str
    s3_prefix: str
    tab_color: str
    active_training_run_id: UUID | None = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}
