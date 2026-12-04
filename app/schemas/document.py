from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from app.db.models import Document, DocumentStatus


class DocumentResponse(BaseModel):
    id: UUID
    knowledge_base_id: UUID
    filename: str
    version_id: UUID
    content_hash: str
    content_type: str
    size_bytes: int
    s3_key: str
    status: DocumentStatus
    created_at: datetime

    model_config = {"from_attributes": True}

    @classmethod
    def from_document(cls, document: Document) -> "DocumentResponse":
        """Flatten the current version onto the document response."""
        current = document.current_version
        if current is None:
            raise ValueError("Document has no current version")
        return cls(
            id=document.id,
            knowledge_base_id=document.knowledge_base_id,
            filename=document.filename,
            version_id=current.id,
            content_hash=current.content_hash,
            content_type=document.content_type,
            size_bytes=document.size_bytes,
            s3_key=document.s3_key,
            status=document.status,
            created_at=document.created_at,
        )


class DocumentDuplicateDetail(BaseModel):
    detail: str = Field(default="A file with this name and content already exists")
    document_id: UUID
    version_id: UUID
    content_hash: str
