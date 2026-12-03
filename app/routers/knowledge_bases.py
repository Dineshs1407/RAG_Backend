from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import KnowledgeBase
from app.db.session import get_db
from app.schemas.knowledge_base import KnowledgeBaseCreate, KnowledgeBaseResponse
from app.services import s3

router = APIRouter(prefix="/knowledge-bases", tags=["knowledge-bases"])

TAB_COLORS = ["#b45309", "#0f766e", "#1d4ed8", "#a16207", "#9f1239"]


@router.get("", response_model=list[KnowledgeBaseResponse])
async def list_knowledge_bases(db: AsyncSession = Depends(get_db)) -> list[KnowledgeBase]:
    result = await db.execute(
        select(KnowledgeBase).order_by(KnowledgeBase.created_at.desc())
    )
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
    except Exception as exc:  # noqa: BLE001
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
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found")
    return kb
