from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, DocumentStatus, KnowledgeBase
from app.db.session import get_db
from app.schemas.document import DocumentResponse
from app.services import parsing, s3

router = APIRouter(prefix="/knowledge-bases", tags=["documents"])


@router.get("/{knowledge_base_id}/documents", response_model=list[DocumentResponse])
async def list_documents(
    knowledge_base_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> list[Document]:
    kb = await db.get(KnowledgeBase, knowledge_base_id)
    if not kb:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found"
        )

    result = await db.execute(
        select(Document)
        .where(Document.knowledge_base_id == knowledge_base_id)
        .order_by(Document.created_at.desc())
    )
    return list(result.scalars().all())


@router.post(
    "/{knowledge_base_id}/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    knowledge_base_id: UUID,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
) -> Document:
    kb = await db.get(KnowledgeBase, knowledge_base_id)
    if not kb:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found"
        )

    filename = file.filename or "upload.bin"
    if not parsing.is_allowed_filename(filename):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Allowed file types: PDF, TXT, MD, DOCX",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file")

    document_id = uuid4()
    content_type = file.content_type or "application/octet-stream"

    try:
        s3_key = s3.upload_document(
            knowledge_base_id=knowledge_base_id,
            document_id=document_id,
            filename=filename,
            content=content,
            content_type=content_type,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to upload to S3: {exc}",
        ) from exc

    document = Document(
        id=document_id,
        knowledge_base_id=knowledge_base_id,
        filename=filename,
        content_type=content_type,
        size_bytes=len(content),
        s3_key=s3_key,
        status=DocumentStatus.uploaded,
    )
    db.add(document)
    await db.commit()
    await db.refresh(document)
    return document
