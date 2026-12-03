"""Hierarchical chunking, chunk storage in Postgres, and versioned indexes.

- chunking_method gains 'recursive' and 'semantic' (main added both at startup
  before Alembic) and 'hierarchical'
- new chunks table (source of truth for chunk text; Qdrant only holds vectors)
- training_runs: chunking_config (JSONB), parent_count; chunk_size/chunk_overlap
  become nullable because only fixed chunking uses them
- knowledge_bases.active_training_run_id: the run chat currently searches

Existing knowledge bases are pointed at their latest succeeded run, so chat
keeps working on old indexes until they are retrained.

Revision ID: 0002_hierarchical_chunking
Revises: 0001_baseline
Create Date: 2026-12-03
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_hierarchical_chunking"
down_revision: str | None = "0001_baseline"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

CHUNK_LEVELS = ("leaf", "parent", "child")


def upgrade() -> None:
    # PostgreSQL 12+ allows ADD VALUE inside a transaction (the new value just
    # can't be used in that same transaction, and this migration doesn't).
    op.execute("ALTER TYPE chunking_method ADD VALUE IF NOT EXISTS 'recursive'")
    op.execute("ALTER TYPE chunking_method ADD VALUE IF NOT EXISTS 'semantic'")
    op.execute("ALTER TYPE chunking_method ADD VALUE IF NOT EXISTS 'hierarchical'")

    bind = op.get_bind()
    postgresql.ENUM(*CHUNK_LEVELS, name="chunk_level").create(bind, checkfirst=True)

    op.add_column("training_runs", sa.Column("chunking_config", postgresql.JSONB(), nullable=True))
    op.add_column(
        "training_runs",
        sa.Column("parent_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.alter_column("training_runs", "chunk_size", existing_type=sa.Integer(), nullable=True)
    op.alter_column("training_runs", "chunk_overlap", existing_type=sa.Integer(), nullable=True)
    # Existing runs are fixed, recursive or semantic. Fixed/recursive units are
    # not recorded: fixed chunking counted characters before it switched to
    # tiktoken tokens. Semantic runs stored max words in chunk_size and the
    # split percentile in chunk_overlap.
    op.execute(
        """
        UPDATE training_runs
        SET chunking_config = CASE
            WHEN chunking_method::text = 'semantic' THEN jsonb_build_object(
                'method', 'semantic',
                'unit', 'words',
                'max_words', chunk_size,
                'percentile', chunk_overlap
            )
            ELSE jsonb_build_object(
                'method', chunking_method::text,
                'chunk_size', chunk_size,
                'chunk_overlap', chunk_overlap
            )
        END
        WHERE chunking_config IS NULL
        """
    )

    op.add_column(
        "knowledge_bases",
        sa.Column("active_training_run_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.create_foreign_key(
        "fk_knowledge_bases_active_training_run_id",
        "knowledge_bases",
        "training_runs",
        ["active_training_run_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.execute(
        """
        UPDATE knowledge_bases kb
        SET active_training_run_id = (
            SELECT tr.id FROM training_runs tr
            WHERE tr.knowledge_base_id = kb.id AND tr.status = 'succeeded'
            ORDER BY tr.finished_at DESC NULLS LAST
            LIMIT 1
        )
        WHERE kb.active_training_run_id IS NULL
        """
    )

    op.create_table(
        "chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "training_run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("training_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "knowledge_base_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "parent_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chunks.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column(
            "level",
            postgresql.ENUM(*CHUNK_LEVELS, name="chunk_level", create_type=False),
            nullable=False,
        ),
        sa.Column("page", sa.Integer(), nullable=True),
        sa.Column("page_end", sa.Integer(), nullable=True),
        sa.Column("section", sa.Text(), nullable=True),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=True),
        sa.Column("char_end", sa.Integer(), nullable=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("char_count", sa.Integer(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index("ix_chunks_training_run_id", "chunks", ["training_run_id"])
    op.create_index("ix_chunks_parent_id", "chunks", ["parent_id"])
    op.create_index("ix_chunks_document_id", "chunks", ["document_id"])
    op.create_index("ix_chunks_knowledge_base_id", "chunks", ["knowledge_base_id"])

    # At most one unfinished run per knowledge base. Runs left pending/running
    # by an earlier server (training ran in-process and died with it) can never
    # finish, so they are closed first.
    op.execute(
        """
        UPDATE training_runs
        SET status = 'failed',
            error = 'Interrupted: the server stopped before this run finished',
            finished_at = now()
        WHERE status IN ('pending', 'running')
        """
    )
    op.create_index(
        "uq_training_runs_one_active_per_kb",
        "training_runs",
        ["knowledge_base_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('pending', 'running')"),
    )


def downgrade() -> None:
    op.drop_index("uq_training_runs_one_active_per_kb", table_name="training_runs")
    op.drop_table("chunks")
    postgresql.ENUM(name="chunk_level").drop(op.get_bind(), checkfirst=True)
    op.drop_constraint(
        "fk_knowledge_bases_active_training_run_id", "knowledge_bases", type_="foreignkey"
    )
    op.drop_column("knowledge_bases", "active_training_run_id")
    # Hierarchical runs have no fixed size/overlap; fill them so NOT NULL holds.
    op.execute("UPDATE training_runs SET chunk_size = 0 WHERE chunk_size IS NULL")
    op.execute("UPDATE training_runs SET chunk_overlap = 0 WHERE chunk_overlap IS NULL")
    op.alter_column("training_runs", "chunk_overlap", existing_type=sa.Integer(), nullable=False)
    op.alter_column("training_runs", "chunk_size", existing_type=sa.Integer(), nullable=False)
    op.drop_column("training_runs", "parent_count")
    op.drop_column("training_runs", "chunking_config")
    # PostgreSQL cannot drop enum values; the added values stay.
