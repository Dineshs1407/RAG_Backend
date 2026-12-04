"""Training: chunk documents, embed them, and index them.

First train for a knowledge base builds a full index:

1. Chunks are written to Postgres and searchable ones are embedded into a new
   Qdrant collection for this run.
2. On success the KB alias moves to that collection and
   ``knowledge_bases.active_training_run_id`` points at the run.
3. The previous collection and its chunk rows are then deleted.

Later trains are incremental: only documents that are not yet ``indexed`` are
parsed, chunked, and upserted into the live collection. Already trained docs
and their vectors are left alone.

If a first train fails, the new collection and rows are discarded and chat is
untouched. If an incremental train fails, the live index keeps serving.

Blocking work (S3, parsing, Bedrock, Qdrant) runs in worker threads so the API
stays responsive while a run is in progress.
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import (
    Chunk,
    ChunkingMethod,
    ChunkLevel,
    Document,
    DocumentStatus,
    KnowledgeBase,
    TrainingRun,
    TrainingStatus,
)
from app.db.session import SessionLocal
from app.services import bedrock_embeddings, chunking, parsing, qdrant_store, s3
from app.services.hierarchical_chunking import (
    HierarchicalSettings,
    count_tokens,
    hierarchical_chunk_pages,
)

logger = logging.getLogger(__name__)

# Seconds to wait after switching indexes before deleting the old one, so chat
# requests that searched the old index just before the switch can finish.
OLD_INDEX_GRACE_SECONDS = 5


@dataclass
class DocumentChunks:
    parents: list[Chunk] = field(default_factory=list)
    searchable: list[Chunk] = field(default_factory=list)  # leaf or child chunks


@dataclass
class BuildResult:
    doc_count: int = 0
    searchable_count: int = 0
    parent_count: int = 0
    document_status: dict[UUID, DocumentStatus] = field(default_factory=dict)
    document_errors: list[str] = field(default_factory=list)
    incremental: bool = False


def hierarchical_settings_for(run: TrainingRun) -> HierarchicalSettings:
    config = run.chunking_config or {}
    return HierarchicalSettings(
        parent_tokens=int(config["parent_tokens"]),
        child_tokens=int(config["child_tokens"]),
        child_overlap_tokens=int(config["child_overlap_tokens"]),
    )


def build_document_chunks(
    run: TrainingRun,
    document: Document,
    pages: list[parsing.PageText],
) -> DocumentChunks:
    """Turn one document's pages into Chunk rows for the run's method."""
    if document.current_version_id is None:
        raise ValueError(f"Document {document.id} has no current version")

    result = DocumentChunks()
    common = {
        "training_run_id": run.id,
        "knowledge_base_id": run.knowledge_base_id,
        "document_id": document.id,
        "version_id": document.current_version_id,
    }

    if run.chunking_method == ChunkingMethod.hierarchical:
        for parent in hierarchical_chunk_pages(pages, hierarchical_settings_for(run)):
            parent_row = Chunk(
                id=uuid.uuid4(),
                level=ChunkLevel.parent,
                parent_id=None,
                page=parent.page_start,
                page_end=parent.page_end,
                section=parent.heading_path,
                chunk_index=parent.chunk_index,
                char_start=parent.char_start,
                char_end=parent.char_end,
                text=parent.text,
                char_count=len(parent.text),
                token_count=parent.token_count,
                **common,
            )
            result.parents.append(parent_row)
            for child in parent.children:
                result.searchable.append(
                    Chunk(
                        id=uuid.uuid4(),
                        level=ChunkLevel.child,
                        parent_id=parent_row.id,
                        page=child.page_start,
                        page_end=child.page_end,
                        section=child.heading_path,
                        chunk_index=child.chunk_index,
                        char_start=child.char_start,
                        char_end=child.char_end,
                        text=child.text,
                        char_count=len(child.text),
                        token_count=child.token_count,
                        **common,
                    )
                )
        return result

    if run.chunking_method == ChunkingMethod.semantic:
        # Imported lazily: it loads spaCy and a sentence-transformers model.
        from app.services.semantic import chunk_pages as semantic_chunk_pages

        leaves = semantic_chunk_pages(
            pages,
            percentile=float(run.chunk_overlap),
            max_words=run.chunk_size,
        )
    else:
        leaves = chunking.chunk_pages(
            pages,
            document_id=str(document.id),
            chunk_size=run.chunk_size,
            chunk_overlap=run.chunk_overlap,
            chunking_method=run.chunking_method,
        )
    for leaf in leaves:
        result.searchable.append(
            Chunk(
                id=uuid.uuid4(),
                level=ChunkLevel.leaf,
                parent_id=None,
                page=leaf.page,
                page_end=leaf.page,
                chunk_index=leaf.chunk_index,
                char_start=leaf.char_start,
                char_end=leaf.char_end,
                text=leaf.text,
                char_count=len(leaf.text),
                token_count=count_tokens(leaf.text),
                **common,
            )
        )
    return result


def _point_payload(chunk: Chunk, document: Document) -> dict:
    """Small payload: ids and filter fields only. Text lives in Postgres."""
    return {
        "chunk_id": str(chunk.id),
        "level": chunk.level.value,
        "parent_id": str(chunk.parent_id) if chunk.parent_id else None,
        "knowledge_base_id": str(chunk.knowledge_base_id),
        "document_id": str(chunk.document_id),
        "version_id": str(chunk.version_id),
        "training_run_id": str(chunk.training_run_id),
        "filename": document.filename,
        "page": chunk.page,
        "page_end": chunk.page_end,
        "chunk_index": chunk.chunk_index,
    }


async def run_training_job(training_run_id: UUID) -> None:
    async with SessionLocal() as session:
        run = await session.get(TrainingRun, training_run_id)
        if not run or run.status != TrainingStatus.pending:
            return

        run.status = TrainingStatus.running
        run.started_at = datetime.now(UTC)
        await session.commit()

        try:
            result = await _build_index(session, run)
            await _activate(session, run, result)
        except Exception as exc:
            logger.exception("Training run %s failed", training_run_id)
            await session.rollback()
            await _discard_run(session, training_run_id, str(exc))


async def _build_index(session: AsyncSession, run: TrainingRun) -> BuildResult:
    settings = get_settings()
    knowledge_base = await session.get(KnowledgeBase, run.knowledge_base_id)
    active_id = knowledge_base.active_training_run_id if knowledge_base else None
    is_incremental = active_id is not None and active_id != run.id

    query = (
        select(Document)
        .where(Document.knowledge_base_id == run.knowledge_base_id)
        .order_by(Document.created_at)
    )
    if is_incremental:
        query = query.where(Document.status != DocumentStatus.indexed)

    documents = list((await session.execute(query)).scalars())
    if not documents:
        raise ValueError(
            "No untrained documents to index"
            if is_incremental
            else "No documents uploaded for this knowledge base"
        )

    if is_incremental:
        await asyncio.to_thread(
            qdrant_store.ensure_collection, run.qdrant_collection, settings.embedding_dimensions
        )
    else:
        await asyncio.to_thread(
            qdrant_store.create_collection, run.qdrant_collection, settings.embedding_dimensions
        )

    result = BuildResult(doc_count=len(documents), incremental=is_incremental)
    for document in documents:
        try:
            raw = await asyncio.to_thread(s3.download_object, document.s3_key)
            parser = (run.chunking_config or {}).get("parser", "layout_ocr")
            pages = await asyncio.to_thread(
                parsing.extract_pages, document.filename, raw, parser
            )
            chunks = await asyncio.to_thread(build_document_chunks, run, document, pages)
            if not chunks.searchable:
                result.document_status[document.id] = DocumentStatus.failed
                result.document_errors.append(f"{document.filename}: no extractable text")
                continue

            vectors = await asyncio.to_thread(
                bedrock_embeddings.embed_texts, [chunk.text for chunk in chunks.searchable]
            )
            await asyncio.to_thread(
                qdrant_store.upsert_points,
                collection_name=run.qdrant_collection,
                ids=[str(chunk.id) for chunk in chunks.searchable],
                vectors=vectors,
                payloads=[_point_payload(chunk, document) for chunk in chunks.searchable],
            )
        except Exception as exc:  # one bad file must not sink the run
            logger.exception("Failed to index document %s", document.id)
            result.document_status[document.id] = DocumentStatus.failed
            result.document_errors.append(f"{document.filename}: {exc}")
            continue

        # Parents first: children reference them through a foreign key.
        session.add_all(chunks.parents)
        await session.flush()
        session.add_all(chunks.searchable)
        await session.flush()

        result.document_status[document.id] = DocumentStatus.indexed
        result.parent_count += len(chunks.parents)
        result.searchable_count += len(chunks.searchable)

    if result.searchable_count == 0:
        raise ValueError(
            "No chunks were produced from uploaded documents"
            + (f" ({'; '.join(result.document_errors)})" if result.document_errors else "")
        )

    await session.commit()  # chunk rows must be visible before chat can reach them
    return result


async def _activate(session: AsyncSession, run: TrainingRun, result: BuildResult) -> None:
    alias = qdrant_store.collection_name_for(run.knowledge_base_id)
    previous_collection: str | None = None
    if not result.incremental:
        previous_collection = await asyncio.to_thread(
            qdrant_store.point_alias_to, alias, run.qdrant_collection
        )
    elif await asyncio.to_thread(qdrant_store.alias_target, alias) is None:
        # Live collection exists but the alias was never pointed (should be rare).
        previous_collection = await asyncio.to_thread(
            qdrant_store.point_alias_to, alias, run.qdrant_collection
        )

    knowledge_base = await session.get(KnowledgeBase, run.knowledge_base_id)
    knowledge_base.active_training_run_id = run.id
    for document_id, status in result.document_status.items():
        await session.execute(
            update(Document).where(Document.id == document_id).values(status=status)
        )

    run.doc_count = result.doc_count
    run.chunk_count = result.searchable_count
    run.parent_count = result.parent_count
    run.status = TrainingStatus.succeeded
    run.finished_at = datetime.now(UTC)
    run.error = (
        "Some documents could not be indexed: " + "; ".join(result.document_errors)
        if result.document_errors
        else None
    )
    try:
        await session.commit()
    except Exception:
        # Postgres still points at the old run, so the alias must too; otherwise
        # the failure cleanup would delete the collection chat is searching.
        if previous_collection and not result.incremental:
            await asyncio.to_thread(qdrant_store.point_alias_to, alias, previous_collection)
        raise

    if result.incremental:
        return

    await asyncio.sleep(OLD_INDEX_GRACE_SECONDS)
    try:
        if previous_collection and previous_collection != run.qdrant_collection:
            await asyncio.to_thread(qdrant_store.delete_collection, previous_collection)
        await session.execute(
            delete(Chunk).where(
                Chunk.knowledge_base_id == run.knowledge_base_id,
                Chunk.training_run_id != run.id,
            )
        )
        await session.commit()
    except Exception:  # the new index is live; cleanup can be retried
        logger.exception("Cleanup after training run %s failed", run.id)
        await session.rollback()


async def _discard_run(session: AsyncSession, training_run_id: UUID, error: str) -> None:
    """Throw away a failed run's partial index; the live index is untouched."""
    run = await session.get(TrainingRun, training_run_id)
    if run is None:
        return

    knowledge_base = await session.get(KnowledgeBase, run.knowledge_base_id)
    shares_live_collection = bool(
        knowledge_base
        and knowledge_base.active_training_run_id
        and knowledge_base.active_training_run_id != run.id
    )
    # Incremental failures must not delete the live collection they upserted into.
    if not shares_live_collection:
        try:
            await asyncio.to_thread(qdrant_store.delete_collection, run.qdrant_collection)
        except Exception:
            logger.exception("Could not delete collection of failed run %s", training_run_id)

    await session.execute(delete(Chunk).where(Chunk.training_run_id == training_run_id))
    run.status = TrainingStatus.failed
    run.error = error
    run.finished_at = datetime.now(UTC)
    await session.commit()


async def fail_interrupted_runs() -> int:
    """Close runs left pending/running by a previous server process.

    Training runs inside the API process, so a restart kills any run in
    progress; without this the run would stay "running" forever and block new
    retrains. Assumes a single API process (see README).
    """
    async with SessionLocal() as session:
        runs = list(
            (
                await session.execute(
                    select(TrainingRun).where(
                        TrainingRun.status.in_([TrainingStatus.pending, TrainingStatus.running])
                    )
                )
            ).scalars()
        )
        for run in runs:
            await _discard_run(
                session, run.id, "Interrupted: the server restarted before this run finished"
            )
        return len(runs)
