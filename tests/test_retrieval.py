"""Unit tests for parent/child grouping in retrieval (no network, no database)."""

import asyncio
import uuid

import pytest

from app.db.models import Chunk, ChunkLevel
from app.services import rag


def make_chunk(level: ChunkLevel, *, parent_id=None, index=0, text="text", start=0) -> Chunk:
    return Chunk(
        id=uuid.uuid4(),
        training_run_id=uuid.uuid4(),
        knowledge_base_id=uuid.uuid4(),
        document_id=uuid.UUID(int=1),
        version_id=uuid.uuid4(),
        parent_id=parent_id,
        level=level,
        page=1,
        chunk_index=index,
        char_start=start,
        char_end=start + len(text),
        text=text,
        char_count=len(text),
        token_count=1,
    )


@pytest.fixture
def parents(monkeypatch):
    p1 = make_chunk(ChunkLevel.parent, index=0, text="P1 " * 50)
    p2 = make_chunk(ChunkLevel.parent, index=1, text="P2 " * 50)
    p3 = make_chunk(ChunkLevel.parent, index=2, text="P3 " * 50)
    by_id = {p.id: p for p in (p1, p2, p3)}

    async def load(_db, ids):
        return {i: by_id[i] for i in ids if i in by_id}

    async def names(_db, _ids):
        return {uuid.UUID(int=1): "doc.pdf"}

    monkeypatch.setattr(rag, "_load_chunks", load)
    monkeypatch.setattr(rag, "_filenames", names)
    return p1, p2, p3


def candidates(spec):
    """spec: list of (parent, score, child_index) in ranked order."""
    return [
        rag._Candidate(
            score=score, chunk=make_chunk(ChunkLevel.child, parent_id=parent.id, index=index)
        )
        for parent, score, index in spec
    ]


def test_parents_ordered_by_best_child_and_limited(parents) -> None:
    p1, p2, p3 = parents
    ranked = candidates([(p2, 0.9, 5), (p1, 0.8, 1), (p2, 0.7, 6), (p3, 0.6, 9)])
    sources, scores = asyncio.run(rag._parent_sources(None, ranked, top_k=2))
    assert [s["chunk_id"] for s in sources] == [str(p2.id), str(p1.id)]
    assert scores == [0.9, 0.8]
    assert all(s["level"] == "parent" and s["chunking_method"] == "hierarchical" for s in sources)


def test_weak_children_are_not_reported_as_matched(parents) -> None:
    p1, p2, _ = parents
    # top_k=2: only the first two ranked children are "strong"; p1's 0.01 child is noise.
    ranked = candidates([(p1, 0.9, 0), (p2, 0.8, 3), (p1, 0.05, 1), (p1, 0.01, 2)])
    sources, _ = asyncio.run(rag._parent_sources(None, ranked, top_k=2))
    matched = {s["chunk_id"]: [c["chunk_index"] for c in s["matched_children"]] for s in sources}
    assert matched[str(p1.id)] == [0]
    assert matched[str(p2.id)] == [3]


def test_strong_siblings_are_all_reported(parents) -> None:
    p1, _, _ = parents
    ranked = candidates([(p1, 0.9, 2), (p1, 0.85, 1), (p1, 0.8, 3)])
    sources, _ = asyncio.run(rag._parent_sources(None, ranked, top_k=5))
    assert len(sources) == 1
    # Listed in document order, each with its own score.
    assert [c["chunk_index"] for c in sources[0]["matched_children"]] == [1, 2, 3]
    assert [c["score"] for c in sources[0]["matched_children"]] == [0.85, 0.9, 0.8]
