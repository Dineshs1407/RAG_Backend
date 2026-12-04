import enum
import uuid
from datetime import datetime

from sqlalchemy import (
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class DocumentStatus(str, enum.Enum):
    uploaded = "uploaded"
    indexed = "indexed"
    failed = "failed"


class TrainingStatus(str, enum.Enum):
    pending = "pending"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"


class ChunkingMethod(str, enum.Enum):
    fixed = "fixed"
    recursive = "recursive"
    semantic = "semantic"
    hierarchical = "hierarchical"


class ChunkLevel(str, enum.Enum):
    """Where a chunk sits in its chunking hierarchy.

    leaf   -- a fixed-size chunk: embedded, searched and sent to the model as-is.
    parent -- a large hierarchical chunk: never embedded, sent to the model as context.
    child  -- a small hierarchical chunk cut from a parent: embedded and searched.
    """

    leaf = "leaf"
    parent = "parent"
    child = "child"


class VectorStore(str, enum.Enum):
    qdrant = "qdrant"


class MessageRole(str, enum.Enum):
    user = "user"
    assistant = "assistant"
    system = "system"


class KnowledgeBase(Base):
    __tablename__ = "knowledge_bases"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    s3_prefix: Mapped[str] = mapped_column(String(512), nullable=False)
    tab_color: Mapped[str] = mapped_column(String(32), nullable=False, default="#b45309")
    # The training run whose index chat currently searches. Swapped only when a
    # new run finishes successfully, so a failed retrain never breaks chat.
    active_training_run_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(
            "training_runs.id",
            name="fk_knowledge_bases_active_training_run_id",
            ondelete="SET NULL",
            use_alter=True,
        ),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    documents: Mapped[list["Document"]] = relationship(back_populates="knowledge_base")
    training_runs: Mapped[list["TrainingRun"]] = relationship(
        back_populates="knowledge_base",
        foreign_keys="TrainingRun.knowledge_base_id",
    )
    chat_threads: Mapped[list["ChatThread"]] = relationship(back_populates="knowledge_base")


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        Index("ix_documents_knowledge_base_id_filename", "knowledge_base_id", "filename"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    knowledge_base_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("knowledge_bases.id", ondelete="CASCADE"), nullable=False
    )
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    content_type: Mapped[str] = mapped_column(String(255), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    s3_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    status: Mapped[DocumentStatus] = mapped_column(
        Enum(DocumentStatus, name="document_status"),
        nullable=False,
        default=DocumentStatus.uploaded,
    )
    # Points at the stored copy of this file (one version per accepted upload).
    current_version_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(
            "document_versions.id",
            name="fk_documents_current_version_id",
            ondelete="SET NULL",
            use_alter=True,
            deferrable=True,
            initially="deferred",
        ),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    knowledge_base: Mapped[KnowledgeBase] = relationship(back_populates="documents")
    versions: Mapped[list["DocumentVersion"]] = relationship(
        back_populates="document",
        foreign_keys="DocumentVersion.document_id",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    current_version: Mapped["DocumentVersion | None"] = relationship(
        foreign_keys=[current_version_id],
        post_update=True,
    )


class DocumentVersion(Base):
    """One stored copy of an accepted upload. Content identity is content_hash."""

    __tablename__ = "document_versions"
    __table_args__ = (
        Index("ix_document_versions_document_id", "document_id"),
        Index("ix_document_versions_content_hash", "content_hash"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    content_hash: Mapped[str] = mapped_column(String(80), nullable=False)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    document: Mapped[Document] = relationship(
        back_populates="versions",
        foreign_keys=[document_id],
    )


class TrainingRun(Base):
    __tablename__ = "training_runs"
    __table_args__ = (
        # At most one unfinished (pending/running) run per knowledge base.
        Index(
            "uq_training_runs_one_active_per_kb",
            "knowledge_base_id",
            unique=True,
            postgresql_where=text("status IN ('pending', 'running')"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    knowledge_base_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("knowledge_bases.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[TrainingStatus] = mapped_column(
        Enum(TrainingStatus, name="training_status"),
        nullable=False,
        default=TrainingStatus.pending,
    )
    chunking_method: Mapped[ChunkingMethod] = mapped_column(
        Enum(ChunkingMethod, name="chunking_method"),
        nullable=False,
        default=ChunkingMethod.fixed,
    )
    # Fixed chunking settings (characters). Null for other methods.
    chunk_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chunk_overlap: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Full method-specific settings, e.g. hierarchical parent/child sizes in
    # tokens plus the character values they were converted to.
    chunking_config: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    vector_store: Mapped[VectorStore] = mapped_column(
        Enum(VectorStore, name="vector_store"),
        nullable=False,
        default=VectorStore.qdrant,
    )
    embedding_model: Mapped[str] = mapped_column(String(255), nullable=False)
    # The physical Qdrant collection this run writes to (one per run). Chat
    # reaches it through the knowledge base's alias once the run is active.
    qdrant_collection: Mapped[str] = mapped_column(String(255), nullable=False)
    doc_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Number of searchable (embedded) chunks: leaf chunks or child chunks.
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Number of parent chunks (hierarchical only).
    parent_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    knowledge_base: Mapped[KnowledgeBase] = relationship(
        back_populates="training_runs",
        foreign_keys=[knowledge_base_id],
    )


class Chunk(Base):
    """One chunk of one document, produced by one training run.

    Postgres is the source of truth for chunk text. Qdrant only holds vectors
    for searchable chunks (leaf/child), using this row's id as the point id.
    """

    __tablename__ = "chunks"
    __table_args__ = (
        Index("ix_chunks_training_run_id", "training_run_id"),
        Index("ix_chunks_parent_id", "parent_id"),
        Index("ix_chunks_document_id", "document_id"),
        Index("ix_chunks_version_id", "version_id"),
        Index("ix_chunks_knowledge_base_id", "knowledge_base_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    training_run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("training_runs.id", ondelete="CASCADE"), nullable=False
    )
    knowledge_base_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("knowledge_bases.id", ondelete="CASCADE"), nullable=False
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("document_versions.id", ondelete="CASCADE"),
        nullable=False,
    )
    parent_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chunks.id", ondelete="CASCADE"), nullable=True
    )
    level: Mapped[ChunkLevel] = mapped_column(Enum(ChunkLevel, name="chunk_level"), nullable=False)
    # First and last page the chunk covers (PDF only). Fixed and recursive
    # chunks stay within one page; hierarchical chunks may span pages.
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Heading path of the section the chunk starts in, e.g. "3 Refunds > 3.2 Exceptions".
    section: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Order of the chunk among chunks of the same level in its document.
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    # Character offsets: into the document text for hierarchical chunks, into
    # the page text for fixed/recursive chunks (None if it could not be located).
    char_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    char_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    char_count: Mapped[int] = mapped_column(Integer, nullable=False)
    # tiktoken cl100k_base tokens, the unit every chunking method is sized in.
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class ChatThread(Base):
    __tablename__ = "chat_threads"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    knowledge_base_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("knowledge_bases.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False, default="New chat")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    knowledge_base: Mapped[KnowledgeBase] = relationship(back_populates="chat_threads")
    messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="thread",
        order_by="ChatMessage.created_at",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    thread_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chat_threads.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[MessageRole] = mapped_column(
        Enum(MessageRole, name="message_role"),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    thread: Mapped[ChatThread] = relationship(back_populates="messages")
    metrics: Mapped["ChatMessageMetrics | None"] = relationship(
        back_populates="message",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class ChatMessageMetrics(Base):
    __tablename__ = "chat_message_metrics"

    message_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("chat_messages.id", ondelete="CASCADE"),
        primary_key=True,
    )
    model_id: Mapped[str] = mapped_column(String(255), nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(255), nullable=False)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ttft_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    retrieved_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    top_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    avg_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    sources: Mapped[dict | list | None] = mapped_column(JSONB, nullable=True)
    chunking_run_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("training_runs.id", ondelete="SET NULL"),
        nullable=True,
    )

    message: Mapped[ChatMessage] = relationship(back_populates="metrics")
