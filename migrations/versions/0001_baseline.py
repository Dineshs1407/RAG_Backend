"""Baseline: the schema as it was before migrations were introduced.

Earlier versions created tables with Base.metadata.create_all on startup. This
revision creates the same tables only when they are missing, so it is safe on
both an empty database and one that create_all already built.

Revision ID: 0001_baseline
Revises:
Create Date: 2026-12-03
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_baseline"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ENUMS = {
    "document_status": ("uploaded", "indexed", "failed"),
    "training_status": ("pending", "running", "succeeded", "failed"),
    "chunking_method": ("fixed",),
    "vector_store": ("qdrant",),
    "message_role": ("user", "assistant", "system"),
}


def _enum(name: str) -> postgresql.ENUM:
    return postgresql.ENUM(*ENUMS[name], name=name, create_type=False)


def upgrade() -> None:
    bind = op.get_bind()
    for name, values in ENUMS.items():
        postgresql.ENUM(*values, name=name).create(bind, checkfirst=True)

    existing = set(sa.inspect(bind).get_table_names())

    if "knowledge_bases" not in existing:
        op.create_table(
            "knowledge_bases",
            sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
            sa.Column("name", sa.String(255), nullable=False),
            sa.Column("description", sa.Text(), nullable=False),
            sa.Column("s3_prefix", sa.String(512), nullable=False),
            sa.Column("tab_color", sa.String(32), nullable=False),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
                nullable=False,
            ),
            sa.Column(
                "updated_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
                nullable=False,
            ),
        )

    if "documents" not in existing:
        op.create_table(
            "documents",
            sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
            sa.Column(
                "knowledge_base_id",
                postgresql.UUID(as_uuid=True),
                sa.ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("filename", sa.String(512), nullable=False),
            sa.Column("content_type", sa.String(255), nullable=False),
            sa.Column("size_bytes", sa.Integer(), nullable=False),
            sa.Column("s3_key", sa.String(1024), nullable=False),
            sa.Column("status", _enum("document_status"), nullable=False),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
                nullable=False,
            ),
        )

    if "training_runs" not in existing:
        op.create_table(
            "training_runs",
            sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
            sa.Column(
                "knowledge_base_id",
                postgresql.UUID(as_uuid=True),
                sa.ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("status", _enum("training_status"), nullable=False),
            sa.Column("chunking_method", _enum("chunking_method"), nullable=False),
            sa.Column("chunk_size", sa.Integer(), nullable=False),
            sa.Column("chunk_overlap", sa.Integer(), nullable=False),
            sa.Column("vector_store", _enum("vector_store"), nullable=False),
            sa.Column("embedding_model", sa.String(255), nullable=False),
            sa.Column("qdrant_collection", sa.String(255), nullable=False),
            sa.Column("doc_count", sa.Integer(), nullable=False),
            sa.Column("chunk_count", sa.Integer(), nullable=False),
            sa.Column("error", sa.Text(), nullable=True),
            sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
                nullable=False,
            ),
        )

    if "chat_threads" not in existing:
        op.create_table(
            "chat_threads",
            sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
            sa.Column(
                "knowledge_base_id",
                postgresql.UUID(as_uuid=True),
                sa.ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("title", sa.String(255), nullable=False),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
                nullable=False,
            ),
            sa.Column(
                "updated_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
                nullable=False,
            ),
        )

    if "chat_messages" not in existing:
        op.create_table(
            "chat_messages",
            sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
            sa.Column(
                "thread_id",
                postgresql.UUID(as_uuid=True),
                sa.ForeignKey("chat_threads.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("role", _enum("message_role"), nullable=False),
            sa.Column("content", sa.Text(), nullable=False),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
                nullable=False,
            ),
        )

    if "chat_message_metrics" not in existing:
        op.create_table(
            "chat_message_metrics",
            sa.Column(
                "message_id",
                postgresql.UUID(as_uuid=True),
                sa.ForeignKey("chat_messages.id", ondelete="CASCADE"),
                primary_key=True,
            ),
            sa.Column("model_id", sa.String(255), nullable=False),
            sa.Column("embedding_model", sa.String(255), nullable=False),
            sa.Column("latency_ms", sa.Integer(), nullable=False),
            sa.Column("ttft_ms", sa.Integer(), nullable=True),
            sa.Column("prompt_tokens", sa.Integer(), nullable=True),
            sa.Column("completion_tokens", sa.Integer(), nullable=True),
            sa.Column("total_tokens", sa.Integer(), nullable=True),
            sa.Column("retrieved_count", sa.Integer(), nullable=False),
            sa.Column("top_score", sa.Float(), nullable=True),
            sa.Column("avg_score", sa.Float(), nullable=True),
            sa.Column("sources", postgresql.JSONB(), nullable=True),
            sa.Column(
                "chunking_run_id",
                postgresql.UUID(as_uuid=True),
                sa.ForeignKey("training_runs.id", ondelete="SET NULL"),
                nullable=True,
            ),
        )


def downgrade() -> None:
    for table in (
        "chat_message_metrics",
        "chat_messages",
        "chat_threads",
        "training_runs",
        "documents",
        "knowledge_bases",
    ):
        op.drop_table(table)
    bind = op.get_bind()
    for name in ENUMS:
        postgresql.ENUM(name=name).drop(bind, checkfirst=True)
