from datetime import datetime
from uuid import UUID

from pydantic import BaseModel

from app.db.models import DocumentStatus


class DocumentResponse(BaseModel):
    id: UUID
    knowledge_base_id: UUID
    filename: str
    content_type: str
    size_bytes: int
    s3_key: str
    status: DocumentStatus
    created_at: datetime

    model_config = {"from_attributes": True}
