import asyncio
import json
import queue
import threading
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from time import perf_counter
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import get_settings
from app.db.models import (
    ChatMessage,
    ChatMessageMetrics,
    ChatThread,
    KnowledgeBase,
    MessageRole,
    TrainingRun,
    TrainingStatus,
)
from app.db.session import get_db
from app.schemas.chat import (
    ChatMessageCreate,
    ChatMessageResponse,
    ChatThreadCreate,
    ChatThreadResponse,
)
from app.services import bedrock_llm, rag

router = APIRouter(tags=["chats"])


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@router.post(
    "/knowledge-bases/{knowledge_base_id}/chats",
    response_model=ChatThreadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_chat_thread(
    knowledge_base_id: UUID,
    payload: ChatThreadCreate,
    db: AsyncSession = Depends(get_db),
) -> ChatThread:
    kb = await db.get(KnowledgeBase, knowledge_base_id)
    if not kb:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found"
        )

    thread = ChatThread(
        knowledge_base_id=knowledge_base_id,
        title=payload.title.strip() or "New chat",
    )
    db.add(thread)
    await db.commit()
    await db.refresh(thread)
    return thread


@router.get(
    "/knowledge-bases/{knowledge_base_id}/chats",
    response_model=list[ChatThreadResponse],
)
async def list_chat_threads(
    knowledge_base_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> list[ChatThread]:
    kb = await db.get(KnowledgeBase, knowledge_base_id)
    if not kb:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found"
        )

    result = await db.execute(
        select(ChatThread)
        .where(ChatThread.knowledge_base_id == knowledge_base_id)
        .order_by(ChatThread.updated_at.desc())
    )
    return list(result.scalars().all())


@router.delete("/chats/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_chat_thread(
    thread_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> None:
    result = await db.execute(delete(ChatThread).where(ChatThread.id == thread_id))
    if result.rowcount == 0:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat thread not found")
    await db.commit()


@router.get("/chats/{thread_id}/messages", response_model=list[ChatMessageResponse])
async def list_messages(
    thread_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> list[ChatMessage]:
    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.thread_id == thread_id)
        .options(selectinload(ChatMessage.metrics))
        .order_by(ChatMessage.created_at.asc())
    )
    messages = list(result.scalars().all())
    if not messages:
        thread = await db.get(ChatThread, thread_id)
        if not thread:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Chat thread not found"
            )
    return messages


@router.post(
    "/chats/{thread_id}/messages",
    response_model=list[ChatMessageResponse],
    status_code=status.HTTP_201_CREATED,
)
async def post_message(
    thread_id: UUID,
    payload: ChatMessageCreate,
    db: AsyncSession = Depends(get_db),
) -> list[ChatMessage]:
    thread = await db.get(ChatThread, thread_id)
    if not thread:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat thread not found")

    user_message = ChatMessage(
        thread_id=thread_id,
        role=MessageRole.user,
        content=payload.content.strip(),
    )
    db.add(user_message)
    await db.flush()

    latest_run_result = await db.execute(
        select(TrainingRun)
        .where(
            TrainingRun.knowledge_base_id == thread.knowledge_base_id,
            TrainingRun.status == TrainingStatus.succeeded,
        )
        .order_by(TrainingRun.finished_at.desc())
        .limit(1)
    )
    latest_run = latest_run_result.scalar_one_or_none()

    started = perf_counter()
    try:
        answer = await asyncio.to_thread(
            rag.answer_question,
            knowledge_base_id=thread.knowledge_base_id,
            question=user_message.content,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Chat generation failed: {exc}",
        ) from exc
    latency_ms = int((perf_counter() - started) * 1000)

    assistant_message = ChatMessage(
        thread_id=thread_id,
        role=MessageRole.assistant,
        content=answer["content"],
    )
    db.add(assistant_message)
    await db.flush()

    metrics = ChatMessageMetrics(
        message_id=assistant_message.id,
        model_id=answer["model_id"],
        embedding_model=answer["embedding_model"],
        latency_ms=latency_ms,
        ttft_ms=None,
        prompt_tokens=answer["prompt_tokens"],
        completion_tokens=answer["completion_tokens"],
        total_tokens=answer["total_tokens"],
        retrieved_count=answer["retrieved_count"],
        top_score=answer["top_score"],
        avg_score=answer["avg_score"],
        sources=answer["sources"],
        chunking_run_id=latest_run.id if latest_run else None,
    )
    db.add(metrics)

    if thread.title == "New chat":
        thread.title = user_message.content[:80]
    thread.updated_at = datetime.now(UTC)

    await db.commit()

    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.id.in_([user_message.id, assistant_message.id]))
        .options(selectinload(ChatMessage.metrics))
        .order_by(ChatMessage.created_at.asc())
    )
    return list(result.scalars().all())


@router.post("/chats/{thread_id}/messages/stream")
async def stream_message(
    thread_id: UUID,
    payload: ChatMessageCreate,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    thread = await db.get(ChatThread, thread_id)
    if not thread:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat thread not found")

    content = payload.content.strip()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Message content is required"
        )

    knowledge_base_id = thread.knowledge_base_id
    settings = get_settings()

    async def event_stream() -> AsyncIterator[str]:
        user_message = ChatMessage(
            thread_id=thread_id,
            role=MessageRole.user,
            content=content,
        )
        db.add(user_message)
        await db.flush()
        await db.refresh(user_message)

        yield _sse(
            "user_message",
            {
                "id": str(user_message.id),
                "thread_id": str(thread_id),
                "role": "user",
                "content": user_message.content,
                "created_at": user_message.created_at.isoformat()
                if user_message.created_at
                else None,
            },
        )

        latest_run_result = await db.execute(
            select(TrainingRun)
            .where(
                TrainingRun.knowledge_base_id == knowledge_base_id,
                TrainingRun.status == TrainingStatus.succeeded,
            )
            .order_by(TrainingRun.finished_at.desc())
            .limit(1)
        )
        latest_run = latest_run_result.scalar_one_or_none()

        started = perf_counter()
        ttft_ms: int | None = None
        content_parts: list[str] = []
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        total_tokens: int | None = None

        try:
            sources, scores = await asyncio.to_thread(
                rag.retrieve_sources,
                knowledge_base_id=knowledge_base_id,
                question=content,
            )
            yield _sse("sources", {"sources": sources})

            system_prompt, user_prompt = rag.build_prompts(question=content, sources=sources)

            token_queue: queue.Queue = queue.Queue()

            def produce_tokens() -> None:
                try:
                    for chunk in bedrock_llm.stream_answer(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                    ):
                        token_queue.put(("chunk", chunk))
                    token_queue.put(("end", None))
                except Exception as exc:
                    token_queue.put(("error", exc))

            threading.Thread(target=produce_tokens, daemon=True).start()

            while True:
                kind, value = await asyncio.to_thread(token_queue.get)
                if kind == "error":
                    raise value
                if kind == "end":
                    break

                chunk = value
                if chunk.text:
                    if ttft_ms is None:
                        ttft_ms = int((perf_counter() - started) * 1000)
                    content_parts.append(chunk.text)
                    yield _sse("token", {"text": chunk.text})
                if chunk.done:
                    prompt_tokens = chunk.prompt_tokens
                    completion_tokens = chunk.completion_tokens
                    total_tokens = chunk.total_tokens

            latency_ms = int((perf_counter() - started) * 1000)
            full_content = "".join(content_parts).strip()

            assistant_message = ChatMessage(
                thread_id=thread_id,
                role=MessageRole.assistant,
                content=full_content,
            )
            db.add(assistant_message)
            await db.flush()

            metrics = ChatMessageMetrics(
                message_id=assistant_message.id,
                model_id=settings.bedrock_chat_model,
                embedding_model=settings.bedrock_embedding_model,
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                retrieved_count=len(sources),
                top_score=max(scores) if scores else None,
                avg_score=(sum(scores) / len(scores)) if scores else None,
                sources=sources,
                chunking_run_id=latest_run.id if latest_run else None,
            )
            db.add(metrics)

            if thread.title == "New chat":
                thread.title = content[:80]
            thread.updated_at = datetime.now(UTC)
            await db.commit()
            await db.refresh(assistant_message)

            yield _sse(
                "done",
                {
                    "assistant_message": {
                        "id": str(assistant_message.id),
                        "thread_id": str(thread_id),
                        "role": "assistant",
                        "content": full_content,
                        "created_at": assistant_message.created_at.isoformat()
                        if assistant_message.created_at
                        else None,
                        "metrics": {
                            "model_id": metrics.model_id,
                            "embedding_model": metrics.embedding_model,
                            "latency_ms": metrics.latency_ms,
                            "ttft_ms": metrics.ttft_ms,
                            "prompt_tokens": metrics.prompt_tokens,
                            "completion_tokens": metrics.completion_tokens,
                            "total_tokens": metrics.total_tokens,
                            "retrieved_count": metrics.retrieved_count,
                            "top_score": metrics.top_score,
                            "avg_score": metrics.avg_score,
                            "sources": metrics.sources,
                            "chunking_run_id": str(metrics.chunking_run_id)
                            if metrics.chunking_run_id
                            else None,
                        },
                    }
                },
            )
        except Exception as exc:
            await db.rollback()
            yield _sse("error", {"detail": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
