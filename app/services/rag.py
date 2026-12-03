import re
from uuid import UUID

from app.core.config import get_settings
from app.services import bedrock_embeddings, bedrock_llm, qdrant_store

SYSTEM_PROMPT = (
    "You are Knowledge Chat, a careful assistant that answers only from the provided "
    "knowledge base excerpts. If the excerpts do not contain the answer, say you "
    "do not know. When the user asks about a numbered section, prefer excerpts "
    "that explicitly name that section. Cite filenames and page numbers briefly "
    "when helpful."
)

SECTION_RE = re.compile(r"\bsection\s+(\d+)\b", re.IGNORECASE)


def _format_source_label(payload: dict) -> str:
    filename = str(payload.get("filename") or "document")
    page = payload.get("page")
    if page is not None:
        return f"{filename} (p. {page})"
    return filename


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


def _point_to_source(payload: dict, *, knowledge_base_id: UUID, score: float) -> dict:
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
    }


def retrieve_sources(*, knowledge_base_id: UUID, question: str) -> tuple[list[dict], list[float]]:
    settings = get_settings()
    collection = qdrant_store.collection_name_for(knowledge_base_id)
    top_k = settings.rag_top_k
    sections = _section_numbers(question)

    query_vector = bedrock_embeddings.embed_query(question)
    # Pull a wider vector pool, then re-rank with section/keyword boosts.
    hits = qdrant_store.search(
        collection_name=collection,
        query_vector=query_vector,
        top_k=max(top_k * 4, 20),
    )

    ranked: dict[str, tuple[float, dict]] = {}

    for hit in hits:
        payload = hit.payload or {}
        text = str(payload.get("text") or "")
        vector_score = float(hit.score or 0.0)
        boost = _section_match_score(text, sections)
        combined = vector_score + boost
        key = str(payload.get("chunk_id") or hit.id)
        ranked[key] = (
            combined,
            _point_to_source(payload, knowledge_base_id=knowledge_base_id, score=combined),
        )

    # For "Section N" questions, force-include chunks that literally name that section.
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
                _point_to_source(payload, knowledge_base_id=knowledge_base_id, score=combined),
            )

    ordered = sorted(ranked.values(), key=lambda item: item[0], reverse=True)[:top_k]
    sources = [item[1] for item in ordered]
    scores = [item[0] for item in ordered]
    return sources, scores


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


def answer_question(*, knowledge_base_id: UUID, question: str) -> dict:
    settings = get_settings()
    sources, scores = retrieve_sources(
        knowledge_base_id=knowledge_base_id,
        question=question,
    )
    system_prompt, user_prompt = build_prompts(question=question, sources=sources)
    completion = bedrock_llm.generate_answer(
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
