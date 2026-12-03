from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from app.db.models import ChunkingMethod, TrainingStatus, VectorStore


class RetrainRequest(BaseModel):
    chunking_method: ChunkingMethod = ChunkingMethod.fixed
    chunk_size: int = Field(default=512, ge=50, le=20000)
    chunk_overlap: int = Field(default=50, ge=0, le=5000)
    vector_store: VectorStore = VectorStore.qdrant

    @model_validator(mode="after")
    def validate_overlap(self) -> "RetrainRequest":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        if self.chunking_method not in (ChunkingMethod.fixed, ChunkingMethod.recursive):
            raise ValueError("Unsupported chunking method")
        if self.vector_store != VectorStore.qdrant:
            raise ValueError("Only qdrant vector store is supported in v1")
        return self


class TrainingRunResponse(BaseModel):
    id: UUID
    knowledge_base_id: UUID
    status: TrainingStatus
    chunking_method: ChunkingMethod
    chunk_size: int
    chunk_overlap: int
    vector_store: VectorStore
    embedding_model: str
    qdrant_collection: str
    doc_count: int
    chunk_count: int
    error: str | None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime

    model_config = {"from_attributes": True}
