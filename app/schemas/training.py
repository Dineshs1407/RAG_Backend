from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from app.db.models import ChunkingMethod, TrainingStatus, VectorStore


class RetrainRequest(BaseModel):
    """Retrain settings.

    For fixed and recursive chunking, chunk_size and chunk_overlap are token counts.
    For semantic chunking, chunk_size is the maximum words per chunk and
    chunk_overlap stores the split percentile (0-100).
    """

    chunking_method: ChunkingMethod = ChunkingMethod.fixed
    chunk_size: int = Field(default=512, ge=50, le=20000)
    chunk_overlap: int = Field(default=50, ge=0, le=5000)
    vector_store: VectorStore = VectorStore.qdrant

    @model_validator(mode="after")
    def validate_chunking(self) -> "RetrainRequest":
        if self.vector_store != VectorStore.qdrant:
            raise ValueError("Only qdrant vector store is supported in v1")
        if self.chunking_method in (ChunkingMethod.fixed, ChunkingMethod.recursive):
            if self.chunk_overlap >= self.chunk_size:
                raise ValueError("chunk_overlap must be less than chunk_size")
            return self
        if self.chunking_method == ChunkingMethod.semantic:
            if not 50 <= self.chunk_size <= 2000:
                raise ValueError(
                    "For semantic chunking, chunk_size is max words and must be 50-2000"
                )
            if self.chunk_overlap > 100:
                raise ValueError(
                    "For semantic chunking, chunk_overlap is the split percentile (0-100)"
                )
            return self
        raise ValueError("Unsupported chunking method")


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
