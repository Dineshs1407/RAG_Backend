import asyncio
import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import KnowledgeBase
from app.db.session import get_db
from app.schemas.knowledge_base import KnowledgeBaseCreate, KnowledgeBaseResponse
from app.services import qdrant_store, s3

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/knowledge-bases", tags=["knowledge-bases"])

TAB_COLORS = ["#b45309", "#0f766e", "#1d4ed8", "#a16207", "#9f1239"]


@router.get("", response_model=list[KnowledgeBaseResponse])
async def list_knowledge_bases(db: AsyncSession = Depends(get_db)) -> list[KnowledgeBase]:
    result = await db.execute(select(KnowledgeBase).order_by(KnowledgeBase.created_at.desc()))
    return list(result.scalars().all())


@router.post("", response_model=KnowledgeBaseResponse, status_code=status.HTTP_201_CREATED)
async def create_knowledge_base(
    payload: KnowledgeBaseCreate,
    db: AsyncSession = Depends(get_db),
) -> KnowledgeBase:
    name = payload.name.strip()
    description = payload.description.strip()
    if not name or not description:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Name and description are required",
        )

    count_result = await db.execute(select(KnowledgeBase))
    existing_count = len(list(count_result.scalars().all()))
    kb = KnowledgeBase(
        name=name,
        description=description,
        s3_prefix="",
        tab_color=TAB_COLORS[existing_count % len(TAB_COLORS)],
    )
    db.add(kb)
    await db.flush()

    try:
        prefix = s3.create_knowledge_base_prefix(kb.id)
    except Exception as exc:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to create S3 folder: {exc}",
        ) from exc

    kb.s3_prefix = prefix
    await db.commit()
    await db.refresh(kb)
    return kb


@router.get("/{knowledge_base_id}", response_model=KnowledgeBaseResponse)
async def get_knowledge_base(
    knowledge_base_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> KnowledgeBase:
    kb = await db.get(KnowledgeBase, knowledge_base_id)
    if not kb:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found"
        )
    return kb


@router.delete("/{knowledge_base_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_knowledge_base(
    knowledge_base_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> Response:
    kb = await db.get(KnowledgeBase, knowledge_base_id)
    if not kb:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found"
        )

    prefix = kb.s3_prefix
    collection = qdrant_store.collection_name_for(knowledge_base_id)

    # DB FKs use ON DELETE CASCADE for documents, training_runs, chat_threads
    # (and threads cascade to messages/metrics). Use SQL DELETE so the ORM does
    # not try to NULL out child FKs.
    await db.execute(delete(KnowledgeBase).where(KnowledgeBase.id == knowledge_base_id))
    await db.commit()

    try:
        await asyncio.to_thread(s3.delete_prefix, prefix)
    except Exception:  # noqa: BLE001
        logger.exception("Failed to delete S3 prefix for knowledge base %s", knowledge_base_id)

    try:
        await asyncio.to_thread(qdrant_store.delete_collection, collection)
    except Exception:  # noqa: BLE001
        logger.exception(
            "Failed to delete Qdrant collection for knowledge base %s", knowledge_base_id
        )

    return Response(status_code=status.HTTP_204_NO_CONTENT)
