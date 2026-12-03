"""Retrieval and prompt building for chat.

Retrieval searches the knowledge base's Qdrant alias, then loads chunk text
from Postgres (the source of truth) by point id:

* fixed and recursive chunking: the best leaf chunks are sent to the model.
* hierarchical chunking: children are what match; they are grouped by parent
  and the parents are sent to the model, each listing the children that
  matched inside it.

Indexes built before chunks were stored in Postgres keep their text in the
Qdrant payload; they are served by the legacy path until retrained.
"""

import asyncio
import re
from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import Chunk, ChunkLevel, Document, KnowledgeBase, TrainingRun
from app.services import bedrock_embeddings, bedrock_llm, qdrant_store

SYSTEM_PROMPT = (
    "You are Knowledge Chat, a careful assistant that answers only from the provided "
    "knowledge base excerpts. If the excerpts do not contain the answer, say you "
    "do not know. When the user asks about a numbered section, prefer excerpts "
    "that explicitly name that section. Cite filenames and page numbers briefly "
    "when helpful."
)

SECTION_RE = re.compile(r"\bsection\s+(\d+)\b", re.IGNORECASE)
SECTION_SCAN_LIMIT = 50


def _format_source_label(payload: dict) -> str:
    filename = str(payload.get("filename") or "document")
    page = payload.get("page")
    page_end = payload.get("page_end")
    label = filename
    if page is not None and page_end is not None and page_end != page:
        label = f"{filename} (pp. {page}-{page_end})"
    elif page is not None:
        label = f"{filename} (p. {page})"
    section = payload.get("section")
    return f"{label} | {section}" if section else label


def _section_numbers(question: str) -> list[int]:
    return [int(match.group(1)) for match in SECTION_RE.finditer(question)]


def _section_match_score(text: str, sections: list[int]) -> float:
    if not sections or not text:
        return 0.0
    lower = text.lower()
    score = 0.0
    for number in sections:
        heading = f"section {number}"
        if heading in lower:
            score += 2.0
        if re.search(rf"\b{number}\.\d+\b", text):
            score += 0.5
    return score


def _source_type(filename: str) -> str:
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return suffix if suffix in {"pdf", "txt", "md", "docx"} else "txt"


# --- new path: chunks in Postgres -------------------------------------------


@dataclass
class _Candidate:
    score: float
    chunk: Chunk


@dataclass
class _ParentGroup:
    parent_id: UUID
    best_score: float
    children: list[_Candidate] = field(default_factory=list)


def _chunk_source(
    chunk: Chunk,
    *,
    filename: str,
    score: float,
    chunking_method: str,
) -> dict:
    return {
        "chunk_id": str(chunk.id),
        "knowledge_base_id": str(chunk.knowledge_base_id),
        "document_id": str(chunk.document_id),
        "filename": filename,
        "page": chunk.page,
        "page_end": chunk.page_end,
        "section": chunk.section,
        "chunk_index": chunk.chunk_index,
        "source_type": _source_type(filename),
        "training_run_id": str(chunk.training_run_id),
        "score": score,
        "text": chunk.text,
        "snippet": chunk.text[:280],
        "level": chunk.level.value,
        "chunking_method": chunking_method,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "token_count": chunk.token_count,
    }


async def _load_chunks(db: AsyncSession, ids: list[UUID]) -> dict[UUID, Chunk]:
    if not ids:
        return {}
    rows = (await db.execute(select(Chunk).where(Chunk.id.in_(ids)))).scalars()
    return {row.id: row for row in rows}


async def _filenames(db: AsyncSession, document_ids: set[UUID]) -> dict[UUID, str]:
    if not document_ids:
        return {}
    rows = await db.execute(
        select(Document.id, Document.filename).where(Document.id.in_(document_ids))
    )
    return {row.id: row.filename for row in rows}


async def _section_chunks(db: AsyncSession, run_id: UUID, sections: list[int]) -> list[Chunk]:
    """Searchable chunks of the active run that literally name a requested section."""
    patterns = [Chunk.text.ilike(f"%section {number}%") for number in sections]
    rows = await db.execute(
        select(Chunk)
        .where(
            Chunk.training_run_id == run_id,
            Chunk.level.in_([ChunkLevel.leaf, ChunkLevel.child]),
            or_(*patterns),
        )
        .limit(SECTION_SCAN_LIMIT)
    )
    return list(rows.scalars())


def _point_chunk_id(hit) -> UUID | None:
    try:
        return UUID(str(hit.id))
    except ValueError:
        return None


async def retrieve_sources(
    db: AsyncSession,
    *,
    knowledge_base_id: UUID,
    question: str,
) -> tuple[list[dict], list[float]]:
    settings = get_settings()
    top_k = settings.rag_top_k
    sections = _section_numbers(question)
    collection = qdrant_store.collection_name_for(knowledge_base_id)

    query_vector = await asyncio.to_thread(bedrock_embeddings.embed_query, question)
    # Pull a wider vector pool, then re-rank with section/keyword boosts.
    hits = await asyncio.to_thread(
        qdrant_store.search,
        collection_name=collection,
        query_vector=query_vector,
        top_k=max(top_k * 4, 20),
    )
    if not hits:
        return [], []

    if any("text" in (hit.payload or {}) for hit in hits):
        return await asyncio.to_thread(
            _legacy_rank, hits, knowledge_base_id=knowledge_base_id, sections=sections, top_k=top_k
        )

    chunks = await _load_chunks(db, [cid for hit in hits if (cid := _point_chunk_id(hit))])
    candidates: dict[UUID, _Candidate] = {}
    for hit in hits:
        chunk = chunks.get(_point_chunk_id(hit))
        if chunk is None:  # index switched mid-request; skip the stale hit
            continue
        score = float(hit.score or 0.0) + _section_match_score(chunk.text, sections)
        candidates[chunk.id] = _Candidate(score=score, chunk=chunk)

    # For "Section N" questions, force-include chunks that literally name that section.
    run = await active_training_run(db, knowledge_base_id)
    if sections and run:
        for chunk in await _section_chunks(db, run.id, sections):
            boost = _section_match_score(chunk.text, sections)
            if boost < 2.0:
                continue
            existing = candidates.get(chunk.id)
            candidates[chunk.id] = _Candidate(
                score=(existing.score if existing else 0.0) + boost,
                chunk=chunk,
            )

    ranked = sorted(candidates.values(), key=lambda item: item.score, reverse=True)
    if not ranked:
        return [], []

    if ranked[0].chunk.level == ChunkLevel.child:
        return await _parent_sources(db, ranked, top_k=top_k)

    top = ranked[:top_k]
    names = await _filenames(db, {item.chunk.document_id for item in top})
    sources = [
        _chunk_source(
            item.chunk,
            filename=names.get(item.chunk.document_id, "document"),
            score=item.score,
            chunking_method=run.chunking_method.value if run else "fixed",
        )
        for item in top
    ]
    return sources, [item.score for item in top]


async def _parent_sources(
    db: AsyncSession,
    ranked: list[_Candidate],
    *,
    top_k: int,
) -> tuple[list[dict], list[float]]:
    """Group matched children by parent; the top_k parents become the sources.

    Parents are chosen in order of their best child. A child is reported as
    "matched" only if it is that parent's best child or ranks among the top_k
    children overall; the wider candidate pool is only for finding parents.
    """
    groups: dict[UUID, _ParentGroup] = {}
    for rank, candidate in enumerate(ranked):  # best first
        parent_id = candidate.chunk.parent_id
        if parent_id is None:
            continue
        group = groups.get(parent_id)
        if group is None:
            if len(groups) >= top_k:
                continue
            group = groups[parent_id] = _ParentGroup(
                parent_id=parent_id, best_score=candidate.score
            )
            group.children.append(candidate)  # the child that selected this parent
        elif rank < top_k:
            group.children.append(candidate)  # another strong match inside the same parent

    parents = await _load_chunks(db, list(groups))
    names = await _filenames(db, {parent.document_id for parent in parents.values()})

    sources: list[dict] = []
    scores: list[float] = []
    for group in groups.values():
        parent = parents.get(group.parent_id)
        if parent is None:
            continue
        filename = names.get(parent.document_id, "document")
        source = _chunk_source(
            parent, filename=filename, score=group.best_score, chunking_method="hierarchical"
        )
        source["matched_children"] = [
            {
                "chunk_id": str(child.chunk.id),
                "chunk_index": child.chunk.chunk_index,
                "page": child.chunk.page,
                "page_end": child.chunk.page_end,
                "score": child.score,
                "text": child.chunk.text,
                "char_start": child.chunk.char_start,
                "char_end": child.chunk.char_end,
                "token_count": child.chunk.token_count,
            }
            for child in sorted(group.children, key=lambda item: item.chunk.chunk_index)
        ]
        sources.append(source)
        scores.append(group.best_score)
    return sources, scores


# --- legacy path: text stored in the Qdrant payload -----------------------


def _legacy_point_to_source(payload: dict, *, knowledge_base_id: UUID, score: float) -> dict:
    text = str(payload.get("text") or "")
    return {
        "chunk_id": payload.get("chunk_id"),
        "knowledge_base_id": payload.get("knowledge_base_id") or str(knowledge_base_id),
        "document_id": payload.get("document_id"),
        "filename": payload.get("filename") or "document",
        "page": payload.get("page"),
        "chunk_index": payload.get("chunk_index"),
        "source_type": payload.get("source_type"),
        "training_run_id": payload.get("training_run_id"),
        "score": score,
        "text": text,
        "snippet": text[:280],
        "level": "leaf",
        "chunking_method": "fixed",
    }


def _legacy_rank(
    hits: list,
    *,
    knowledge_base_id: UUID,
    sections: list[int],
    top_k: int,
) -> tuple[list[dict], list[float]]:
    collection = qdrant_store.collection_name_for(knowledge_base_id)
    ranked: dict[str, tuple[float, dict]] = {}

    for hit in hits:
        payload = hit.payload or {}
        text = str(payload.get("text") or "")
        combined = float(hit.score or 0.0) + _section_match_score(text, sections)
        key = str(payload.get("chunk_id") or hit.id)
        ranked[key] = (
            combined,
            _legacy_point_to_source(payload, knowledge_base_id=knowledge_base_id, score=combined),
        )

    if sections:
        for payload in qdrant_store.scroll_payloads(collection_name=collection):
            text = str(payload.get("text") or "")
            boost = _section_match_score(text, sections)
            if boost < 2.0:
                continue
            key = str(payload.get("chunk_id") or payload.get("_point_id"))
            existing = ranked.get(key)
            combined = (existing[0] if existing else 0.0) + boost
            ranked[key] = (
                combined,
                _legacy_point_to_source(
                    payload, knowledge_base_id=knowledge_base_id, score=combined
                ),
            )

    ordered = sorted(ranked.values(), key=lambda item: item[0], reverse=True)[:top_k]
    return [item[1] for item in ordered], [item[0] for item in ordered]


# --- prompting --------------------------------------------------------------


def build_prompts(*, question: str, sources: list[dict]) -> tuple[str, str]:
    if sources:
        context_blocks = []
        for source in sources:
            label = _format_source_label(source)
            chunk_id = source.get("chunk_id") or "unknown"
            context_blocks.append(f"[{label} | {chunk_id}]\n{source.get('text') or ''}")
        context = "\n\n---\n\n".join(context_blocks)
        user_prompt = (
            f"Excerpts:\n{context}\n\nQuestion: {question}\n\nAnswer using only the excerpts."
        )
    else:
        user_prompt = (
            f"No excerpts were retrieved for this knowledge base.\n\n"
            f"Question: {question}\n\n"
            "Say that no indexed documents are available yet."
        )
    return SYSTEM_PROMPT, user_prompt


async def answer_question(db: AsyncSession, *, knowledge_base_id: UUID, question: str) -> dict:
    settings = get_settings()
    sources, scores = await retrieve_sources(
        db, knowledge_base_id=knowledge_base_id, question=question
    )
    system_prompt, user_prompt = build_prompts(question=question, sources=sources)
    completion = await asyncio.to_thread(
        bedrock_llm.generate_answer,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )

    return {
        "content": completion.content,
        "prompt_tokens": completion.prompt_tokens,
        "completion_tokens": completion.completion_tokens,
        "total_tokens": completion.total_tokens,
        "retrieved_count": len(sources),
        "top_score": max(scores) if scores else None,
        "avg_score": (sum(scores) / len(scores)) if scores else None,
        "sources": sources,
        "model_id": settings.bedrock_chat_model,
        "embedding_model": settings.bedrock_embedding_model,
    }


async def active_training_run(db: AsyncSession, knowledge_base_id: UUID) -> TrainingRun | None:
    knowledge_base = await db.get(KnowledgeBase, knowledge_base_id)
    if not knowledge_base or not knowledge_base.active_training_run_id:
        return None
    return await db.get(TrainingRun, knowledge_base.active_training_run_id)
