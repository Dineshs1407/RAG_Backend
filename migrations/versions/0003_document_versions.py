"""Document versions, content hash, and chunk version_id.

- document_versions: one row per accepted upload (content_hash + filename)
- documents.current_version_id: the stored copy for that document
- chunks.version_id: which file version the chunk was built from

Existing documents are backfilled with one version each. Legacy hashes use a
non-colliding sentinel so real SHA-256 uploads are not rejected as duplicates.

Revision ID: 0003_document_versions
Revises: 0002_hierarchical_chunking
Create Date: 2026-12-04
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003_document_versions"
down_revision: str | None = "0002_hierarchical_chunking"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "document_versions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("content_hash", sa.String(80), nullable=False),
        sa.Column("filename", sa.String(512), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index("ix_document_versions_document_id", "document_versions", ["document_id"])
    op.create_index("ix_document_versions_content_hash", "document_versions", ["content_hash"])

    op.add_column(
        "documents",
        sa.Column("current_version_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    # Deferrable so a document and its versions can be deleted in one transaction
    # despite the circular FK (documents.current_version_id -> document_versions).
    op.create_foreign_key(
        "fk_documents_current_version_id",
        "documents",
        "document_versions",
        ["current_version_id"],
        ["id"],
        ondelete="SET NULL",
        deferrable=True,
        initially="deferred",
    )
    op.create_index(
        "ix_documents_knowledge_base_id_filename",
        "documents",
        ["knowledge_base_id", "filename"],
    )

    # One version per existing document. Sentinel hash cannot match a real upload.
    op.execute(
        """
        INSERT INTO document_versions (id, document_id, content_hash, filename, created_at)
        SELECT gen_random_uuid(), d.id, 'sha256:legacy-' || d.id::text, d.filename, d.created_at
        FROM documents d
        """
    )
    op.execute(
        """
        UPDATE documents d
        SET current_version_id = v.id
        FROM document_versions v
        WHERE v.document_id = d.id AND d.current_version_id IS NULL
        """
    )

    op.add_column(
        "chunks",
        sa.Column("version_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.execute(
        """
        UPDATE chunks c
        SET version_id = d.current_version_id
        FROM documents d
        WHERE c.document_id = d.id AND c.version_id IS NULL
        """
    )
    # Drop orphaned chunk rows that have no document/version (should not happen).
    op.execute("DELETE FROM chunks WHERE version_id IS NULL")
    op.alter_column("chunks", "version_id", nullable=False)
    op.create_foreign_key(
        "fk_chunks_version_id",
        "chunks",
        "document_versions",
        ["version_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_index("ix_chunks_version_id", "chunks", ["version_id"])


def downgrade() -> None:
    op.drop_index("ix_chunks_version_id", table_name="chunks")
    op.drop_constraint("fk_chunks_version_id", "chunks", type_="foreignkey")
    op.drop_column("chunks", "version_id")

    op.drop_index("ix_documents_knowledge_base_id_filename", table_name="documents")
    op.drop_constraint("fk_documents_current_version_id", "documents", type_="foreignkey")
    op.drop_column("documents", "current_version_id")

    op.drop_index("ix_document_versions_content_hash", table_name="document_versions")
    op.drop_index("ix_document_versions_document_id", table_name="document_versions")
    op.drop_table("document_versions")
