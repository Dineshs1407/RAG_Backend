import asyncio
import logging
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import ChunkingMethod, Document, DocumentStatus, TrainingRun, TrainingStatus
from app.db.session import SessionLocal
from app.services import bedrock_embeddings, chunking, parsing, qdrant_store, s3

logger = logging.getLogger(__name__)


async def run_training_job(training_run_id: UUID) -> None:
    settings = get_settings()
    async with SessionLocal() as session:
        run = await session.get(TrainingRun, training_run_id)
        if not run:
            return

        run.status = TrainingStatus.running
        run.started_at = datetime.now(UTC)
        await session.commit()

        try:
            await _execute_training(session, run, settings.embedding_dimensions)
        except Exception as exc:
            logger.exception("Training run %s failed", training_run_id)
            run.status = TrainingStatus.failed
            run.error = str(exc)
            run.finished_at = datetime.now(UTC)
            await session.commit()


async def _execute_training(
    session: AsyncSession,
    run: TrainingRun,
    embedding_dimensions: int,
) -> None:
    result = await session.execute(
        select(Document).where(Document.knowledge_base_id == run.knowledge_base_id)
    )
    documents = list(result.scalars().all())
    if not documents:
        raise ValueError("No documents uploaded for this knowledge base")

    collection = run.qdrant_collection
    qdrant_store.recreate_collection(collection, embedding_dimensions)

    all_vectors: list[list[float]] = []
    all_payloads: list[dict] = []
    total_chunks = 0

    for document in documents:
        try:
            raw = s3.download_object(document.s3_key)
            pages = await asyncio.to_thread(parsing.extract_pages, document.filename, raw)
            if run.chunking_method == ChunkingMethod.semantic:
                from app.services.semantic import chunk_pages as semantic_chunk_pages

                chunks = await asyncio.to_thread(
                    semantic_chunk_pages,
                    pages,
                    percentile=float(run.chunk_overlap),
                    max_words=run.chunk_size,
                )
            else:
                chunks = await asyncio.to_thread(
                    chunking.chunk_pages,
                    pages,
                    document_id=str(document.id),
                    chunk_size=run.chunk_size,
                    chunk_overlap=run.chunk_overlap,
                    chunking_method=run.chunking_method,
                )

            if not chunks:
                document.status = DocumentStatus.failed
                continue

            texts = [chunk.text for chunk in chunks]
            vectors = bedrock_embeddings.embed_texts(texts)
            for chunk, vector in zip(chunks, vectors, strict=True):
                document_id = str(document.id)
                chunk_id = chunking.make_chunk_id(
                    document_id=document_id,
                    page=chunk.page,
                    chunk_index=chunk.chunk_index,
                )
                all_vectors.append(vector)
                all_payloads.append(
                    {
                        "chunk_id": chunk_id,
                        "knowledge_base_id": str(run.knowledge_base_id),
                        "document_id": document_id,
                        "filename": document.filename,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                        "training_run_id": str(run.id),
                        "source_type": chunk.source_type,
                    }
                )

            total_chunks += len(chunks)
            document.status = DocumentStatus.indexed
        except Exception as exc:
            logger.exception("Failed to index document %s", document.id)
            document.status = DocumentStatus.failed
            document_error = str(exc)
            if not run.error:
                run.error = document_error

    if not all_vectors:
        raise ValueError(run.error or "No chunks were produced from uploaded documents")

    qdrant_store.upsert_chunks(
        collection_name=collection,
        vectors=all_vectors,
        payloads=all_payloads,
    )

    run.doc_count = len(documents)
    run.chunk_count = total_chunks
    run.status = TrainingStatus.succeeded
    run.finished_at = datetime.now(UTC)
    run.error = None
    await session.commit()
