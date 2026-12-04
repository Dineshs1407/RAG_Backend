from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from app.db.models import ChunkingMethod, ChunkLevel, TrainingStatus, VectorStore
from app.services.hierarchical_chunking import (
    DEFAULT_CHILD_OVERLAP_TOKENS,
    DEFAULT_CHILD_TOKENS,
    DEFAULT_PARENT_TOKENS,
    ENCODING,
)


class RetrainRequest(BaseModel):
    """Retrain settings.

    For fixed and recursive chunking, chunk_size and chunk_overlap are token counts.
    For semantic chunking, chunk_size is the maximum words per chunk and
    chunk_overlap stores the split percentile (0-100).
    For hierarchical chunking, the parent/child fields below are used instead.
    """

    chunking_method: ChunkingMethod = ChunkingMethod.fixed
    vector_store: VectorStore = VectorStore.qdrant
    # layout_ocr is Docling's layout model plus OCR. granite_vlm is Granite Docling.
    parser: Literal["layout_ocr", "granite_vlm"] = "layout_ocr"

    # Fixed and recursive chunking, in tokens.
    chunk_size: int = Field(default=512, ge=50, le=20000)
    chunk_overlap: int = Field(default=50, ge=0, le=5000)

    # Hierarchical chunking, in tokens. Defaults match the AWS Bedrock Knowledge
    # Bases console. A child is capped at 2000 tokens, well inside the
    # embedding model's input limit.
    parent_chunk_tokens: int = Field(default=DEFAULT_PARENT_TOKENS, ge=200, le=5000)
    child_chunk_tokens: int = Field(default=DEFAULT_CHILD_TOKENS, ge=50, le=2000)
    child_overlap_tokens: int = Field(default=DEFAULT_CHILD_OVERLAP_TOKENS, ge=0, le=1000)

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
        if self.chunking_method == ChunkingMethod.hierarchical:
            if self.child_chunk_tokens >= self.parent_chunk_tokens:
                raise ValueError("child_chunk_tokens must be less than parent_chunk_tokens")
            if self.child_overlap_tokens >= self.child_chunk_tokens:
                raise ValueError("child_overlap_tokens must be less than child_chunk_tokens")
            return self
        raise ValueError("Unsupported chunking method")

    def chunking_config(self) -> dict:
        """The settings recorded on the training run."""
        if self.chunking_method == ChunkingMethod.hierarchical:
            config = {
                "method": "hierarchical",
                "unit": "tokens",
                "encoding": ENCODING,
                "parent_tokens": self.parent_chunk_tokens,
                "child_tokens": self.child_chunk_tokens,
                "child_overlap_tokens": self.child_overlap_tokens,
            }
        elif self.chunking_method == ChunkingMethod.semantic:
            config = {
                "method": "semantic",
                "unit": "words",
                "max_words": self.chunk_size,
                "percentile": self.chunk_overlap,
            }
        else:
            config = {
                "method": self.chunking_method.value,
                "unit": "tokens",
                "encoding": ENCODING,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
            }
        config["parser"] = self.parser
        return config


class TrainingRunResponse(BaseModel):
    id: UUID
    knowledge_base_id: UUID
    status: TrainingStatus
    chunking_method: ChunkingMethod
    chunk_size: int | None
    chunk_overlap: int | None
    chunking_config: dict | None
    vector_store: VectorStore
    embedding_model: str
    qdrant_collection: str
    doc_count: int
    chunk_count: int
    parent_count: int
    error: str | None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime

    model_config = {"from_attributes": True}


class ChunkResponse(BaseModel):
    id: UUID
    training_run_id: UUID
    document_id: UUID
    version_id: UUID
    parent_id: UUID | None
    level: ChunkLevel
    page: int | None
    page_end: int | None
    section: str | None
    chunk_index: int
    char_start: int | None
    char_end: int | None
    char_count: int
    token_count: int
    text: str

    model_config = {"from_attributes": True}
