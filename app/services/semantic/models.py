from dataclasses import dataclass


@dataclass
class Sentence:
    index: int
    text: str


@dataclass
class SemanticChunk:
    chunk_index: int
    text: str
    sentence_start: int
    sentence_end: int
    word_count: int
    boundary_score: float | None
