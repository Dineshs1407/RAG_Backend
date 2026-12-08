from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import Document, DocumentStatus, DocumentVersion, KnowledgeBase
from app.db.session import get_db
from app.schemas.document import DocumentDuplicateDetail, DocumentResponse
from app.services import parsing, s3
from app.services.content_hash import sha256_hex

router = APIRouter(prefix="/knowledge-bases", tags=["documents"])


def _documents_query(knowledge_base_id: UUID):
    return (
        select(Document)
        .where(Document.knowledge_base_id == knowledge_base_id)
        .options(selectinload(Document.current_version))
        .order_by(Document.created_at.desc())
    )


@router.get("/{knowledge_base_id}/documents", response_model=list[DocumentResponse])
async def list_documents(
    knowledge_base_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> list[DocumentResponse]:
    kb = await db.get(KnowledgeBase, knowledge_base_id)
    if not kb:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found"
        )

    result = await db.execute(_documents_query(knowledge_base_id))
    return [DocumentResponse.from_document(document) for document in result.scalars().all()]


@router.post(
    "/{knowledge_base_id}/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_409_CONFLICT: {
            "model": DocumentDuplicateDetail,
            "description": "Same filename and content hash already exist in this knowledge base",
        }
    },
)
async def upload_document(
    knowledge_base_id: UUID,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
) -> DocumentResponse:
    kb = await db.get(KnowledgeBase, knowledge_base_id)
    if not kb:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found"
        )

    filename = file.filename or "upload.bin"
    if not parsing.is_allowed_filename(filename):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Allowed file types: PDF, DOC, DOCX, TXT, MD",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file")

    content_hash = sha256_hex(content)
    duplicate = await db.execute(
        select(Document)
        .join(DocumentVersion, Document.current_version_id == DocumentVersion.id)
        .where(
            Document.knowledge_base_id == knowledge_base_id,
            Document.filename == filename,
            DocumentVersion.content_hash == content_hash,
        )
        .options(selectinload(Document.current_version))
        .limit(1)
    )
    existing = duplicate.scalar_one_or_none()
    if existing is not None and existing.current_version is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "detail": "A file with this name and content already exists",
                "document_id": str(existing.id),
                "version_id": str(existing.current_version.id),
                "content_hash": existing.current_version.content_hash,
            },
        )

    document_id = uuid4()
    version_id = uuid4()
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
    await db.flush()

    version = DocumentVersion(
        id=version_id,
        document_id=document.id,
        content_hash=content_hash,
        filename=filename,
    )
    db.add(version)
    await db.flush()

    document.current_version_id = version.id
    await db.commit()
    loaded = await db.execute(
        select(Document)
        .where(Document.id == document_id)
        .options(selectinload(Document.current_version))
    )
    return DocumentResponse.from_document(loaded.scalar_one())
