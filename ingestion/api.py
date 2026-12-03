"""HTTP API for ingestion.

    POST /knowledge-bases/{kb_id}/documents         upload -> 202 + manifest (status=processing)
    GET  /knowledge-bases/{kb_id}/documents/{id}     manifest (poll until parsed / failed)
    GET  /knowledge-bases/{kb_id}/documents/{id}/parsed   parsed.json (what Dev B reads)

Run:  uvicorn ingestion.api:app --reload --port 8001
"""

import logging
from uuid import UUID

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile, status

from ingestion.config import get_settings
from ingestion.contract import Manifest, ParsedDocument
from ingestion.pipeline import accept_upload, load_manifest, load_parsed, parse_document
from ingestion.storage import DocumentKeys, get_storage
from ingestion.validation import ValidationError, source_type_for

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Hierarchical RAG - Ingestion", version="0.1.0")

READ_PIECE = 1024 * 1024  # 1 MB


async def read_limited(file: UploadFile, max_bytes: int) -> bytes:
    """Read at most max_bytes + 1, so an oversized upload is rejected without
    loading all of it into memory."""
    parts: list[bytes] = []
    total = 0
    while piece := await file.read(READ_PIECE):
        total += len(piece)
        if total > max_bytes:
            raise ValidationError(f"File is larger than {max_bytes // (1024 * 1024)} MB", status_code=413)
        parts.append(piece)
    return b"".join(parts)


@app.post(
    "/knowledge-bases/{knowledge_base_id}/documents",
    response_model=Manifest,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    knowledge_base_id: UUID,
    request: Request,
    background: BackgroundTasks,
    file: UploadFile = File(...),
) -> Manifest:
    settings = get_settings()
    filename = file.filename or "upload"
    try:
        # Cheap checks first: extension and declared size, before reading the body.
        source_type_for(filename)
        declared = request.headers.get("content-length")
        # multipart adds a little overhead around the file, so allow 64 KB extra
        if declared and int(declared) > settings.max_upload_bytes + 64 * 1024:
            raise ValidationError(f"File is larger than {settings.max_upload_mb} MB", status_code=413)

        content = await read_limited(file, settings.max_upload_bytes)
        manifest = accept_upload(str(knowledge_base_id), filename, content)
    except ValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    # Docling takes seconds per page: answer now, parse after the response is sent.
    background.add_task(parse_document, str(knowledge_base_id), manifest.document_id)
    return manifest


@app.get("/knowledge-bases/{knowledge_base_id}/documents/{document_id}", response_model=Manifest)
def get_manifest(knowledge_base_id: UUID, document_id: UUID) -> Manifest:
    keys = DocumentKeys(str(knowledge_base_id), str(document_id))
    if not get_storage().exists(keys.manifest):
        raise HTTPException(status_code=404, detail="Document not found")
    return load_manifest(str(knowledge_base_id), str(document_id))


@app.get(
    "/knowledge-bases/{knowledge_base_id}/documents/{document_id}/parsed",
    response_model=ParsedDocument,
)
def get_parsed(knowledge_base_id: UUID, document_id: UUID) -> ParsedDocument:
    manifest = get_manifest(knowledge_base_id, document_id)
    if manifest.status != "parsed":
        raise HTTPException(status_code=409, detail=f"Document is {manifest.status}")
    return load_parsed(str(knowledge_base_id), str(document_id))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

