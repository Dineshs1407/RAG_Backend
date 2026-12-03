from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import KnowledgeBase, TrainingRun, TrainingStatus
from app.db.session import get_db
from app.schemas.training import RetrainRequest, TrainingRunResponse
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

    succeeded = await db.execute(
        select(TrainingRun.id)
        .where(
            TrainingRun.knowledge_base_id == knowledge_base_id,
            TrainingRun.status == TrainingStatus.succeeded,
        )
        .limit(1)
    )
    if succeeded.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Knowledge base already trained; training can only run once",
        )

    settings = get_settings()
    run = TrainingRun(
        knowledge_base_id=knowledge_base_id,
        status=TrainingStatus.pending,
        chunking_method=payload.chunking_method,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
        vector_store=payload.vector_store,
        embedding_model=settings.bedrock_embedding_model,
        qdrant_collection=qdrant_store.collection_name_for(knowledge_base_id),
    )
    db.add(run)
    await db.commit()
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
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="No training run found"
        )
    return run


@router.get("/training-runs/{training_run_id}", response_model=TrainingRunResponse)
async def get_training_run(
    training_run_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> TrainingRun:
    run = await db.get(TrainingRun, training_run_id)
    if not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Training run not found")
    return run
