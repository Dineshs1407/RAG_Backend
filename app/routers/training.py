from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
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
from app.db.session import get_db
from app.schemas.training import ChunkResponse, RetrainRequest, TrainingRunResponse
from app.services import qdrant_store
from app.services import training as training_service

router = APIRouter(tags=["training"])


@router.post(
    "/knowledge-bases/{knowledge_base_id}/retrain",
    response_model=TrainingRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def retrain_knowledge_base(
    knowledge_base_id: UUID,
    payload: RetrainRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
) -> TrainingRun:
    kb = await db.get(KnowledgeBase, knowledge_base_id)
    if not kb:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found"
        )

    untrained_count = int(
        (
            await db.execute(
                select(func.count())
                .select_from(Document)
                .where(
                    Document.knowledge_base_id == knowledge_base_id,
                    Document.status != DocumentStatus.indexed,
                )
            )
        ).scalar_one()
    )
    if untrained_count == 0:
        total = int(
            (
                await db.execute(
                    select(func.count())
                    .select_from(Document)
                    .where(Document.knowledge_base_id == knowledge_base_id)
                )
            ).scalar_one()
        )
        detail = (
            "No documents uploaded for this knowledge base"
            if total == 0
            else "All documents are already trained"
        )
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=detail)

    settings = get_settings()
    run_id = uuid4()
    active = (
        await db.get(TrainingRun, kb.active_training_run_id) if kb.active_training_run_id else None
    )

    # Incremental trains keep the live collection and the same chunking settings
    # so newly uploaded docs match what chat already searches.
    if active is not None and active.status == TrainingStatus.succeeded:
        run = TrainingRun(
            id=run_id,
            knowledge_base_id=knowledge_base_id,
            status=TrainingStatus.pending,
            chunking_method=active.chunking_method,
            chunk_size=active.chunk_size,
            chunk_overlap=active.chunk_overlap,
            chunking_config=active.chunking_config,
            vector_store=active.vector_store,
            embedding_model=active.embedding_model,
            qdrant_collection=active.qdrant_collection,
        )
    else:
        # Fixed and recursive chunking use chunk_size/chunk_overlap; hierarchical
        # keeps its settings in chunking_config only.
        sized = payload.chunking_method != ChunkingMethod.hierarchical
        run = TrainingRun(
            id=run_id,
            knowledge_base_id=knowledge_base_id,
            status=TrainingStatus.pending,
            chunking_method=payload.chunking_method,
            chunk_size=payload.chunk_size if sized else None,
            chunk_overlap=payload.chunk_overlap if sized else None,
            chunking_config=payload.chunking_config(),
            vector_store=payload.vector_store,
            embedding_model=settings.bedrock_embedding_model,
            qdrant_collection=qdrant_store.run_collection_name(knowledge_base_id, run_id),
        )
    db.add(run)
    try:
        await db.commit()
    except IntegrityError as exc:  # uq_training_runs_one_active_per_kb
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A training run is already in progress for this knowledge base",
        ) from exc
    await db.refresh(run)

    background_tasks.add_task(training_service.run_training_job, run.id)
    return run


@router.get(
    "/knowledge-bases/{knowledge_base_id}/training-runs/latest",
    response_model=TrainingRunResponse,
)
async def get_latest_training_run(
    knowledge_base_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> TrainingRun:
    kb = await db.get(KnowledgeBase, knowledge_base_id)
    if not kb:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found"
        )

    result = await db.execute(
        select(TrainingRun)
        .where(TrainingRun.knowledge_base_id == knowledge_base_id)
        .order_by(TrainingRun.created_at.desc())
        .limit(1)
    )
    run = result.scalar_one_or_none()
    if not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No training run found")
    return run


@router.get(
    "/knowledge-bases/{knowledge_base_id}/training-runs",
    response_model=list[TrainingRunResponse],
)
async def list_training_runs(
    knowledge_base_id: UUID,
    limit: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> list[TrainingRun]:
    kb = await db.get(KnowledgeBase, knowledge_base_id)
    if not kb:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found"
        )

    result = await db.execute(
        select(TrainingRun)
        .where(TrainingRun.knowledge_base_id == knowledge_base_id)
        .order_by(TrainingRun.created_at.desc())
        .limit(limit)
    )
    return list(result.scalars().all())


@router.get("/training-runs/{training_run_id}", response_model=TrainingRunResponse)
async def get_training_run(
    training_run_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> TrainingRun:
    run = await db.get(TrainingRun, training_run_id)
    if not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Training run not found")
    return run


@router.get("/training-runs/{training_run_id}/chunks", response_model=list[ChunkResponse])
async def list_training_run_chunks(
    training_run_id: UUID,
    level: ChunkLevel | None = None,
    document_id: UUID | None = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
) -> list[Chunk]:
    """Inspect the chunks a run produced (only kept for the active run)."""
    run = await db.get(TrainingRun, training_run_id)
    if not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Training run not found")
    query = select(Chunk).where(Chunk.training_run_id == training_run_id)
    if level is not None:
        query = query.where(Chunk.level == level)
    if document_id is not None:
        query = query.where(Chunk.document_id == document_id)
    query = (
        query.order_by(Chunk.document_id, Chunk.level, Chunk.chunk_index)
        .offset(offset)
        .limit(limit)
    )
    return list((await db.execute(query)).scalars().all())


@router.get("/training-runs/{training_run_id}/chunk-counts")
async def training_run_chunk_counts(
    training_run_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> dict[str, int]:
    run = await db.get(TrainingRun, training_run_id)
    if not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Training run not found")
    rows = await db.execute(
        select(Chunk.level, func.count())
        .where(Chunk.training_run_id == training_run_id)
        .group_by(Chunk.level)
    )
    return {level.value: count for level, count in rows}
