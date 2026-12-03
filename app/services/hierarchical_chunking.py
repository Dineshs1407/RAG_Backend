"""Hierarchical (parent/child) chunking, written from scratch.

How it works
------------
A document is chunked in four steps:

    pages -> document text -> sections -> parent chunks -> child chunks

1. Document text. Each page is cleaned and the pages are joined into one text.
   A page map remembers where every page starts, so the pages of any span can
   be looked up. Pages are read one by one, but they are not chunk boundaries:
   a parent or child may run from one page onto the next and then records
   both pages (``page_start``/``page_end``).
2. Sections. Lines that look like headings ("3.2 Refunds", "Section 4",
   "# Title") start a new section. Each section keeps its heading path, e.g.
   "3 Refunds > 3.2 Exceptions". A document with no headings is one section.
3. Parents follow the sections. Consecutive sections are packed into one
   parent while they fit in the parent size; a top-level heading always starts
   a new parent (unless the current one is tiny, such as a lone title).
   "Top-level" is the shallowest heading level in the document: Docling writes
   every PDF heading as "##", so a fixed level 1 would never match there. A
   section larger than a parent is split at the best natural breaks. Parents
   never overlap. A parent lists every section it holds ("2 Refunds; 3 Warranty");
   a child records the section it starts in.
4. Children. Each parent is split into small children that overlap a little.
   Children never cross their parent.

Only children are embedded and searched (small chunks match a question
precisely). When a child matches, its whole parent is sent to the model (large
chunks give the model enough context).

Where a chunk is cut
--------------------
The window is the longest stretch from the chunk start that fits the size.
Inside the second half of that window the splitter looks for the best natural
break, in order: paragraph break, end of a sentence, line break, clause break,
space. It cuts at the last such break; only if there is none (one very long
"word") does it cut at the window's end. Sentence ends rank above line breaks
because PDF text has a line break at the end of every printed line.

Sizes are counted in tokens with tiktoken's ``cl100k_base`` encoding, the same
count fixed and recursive chunking use, so "tokens" means the same thing for
every method. Defaults match AWS Bedrock Knowledge Bases (1500/300/60).
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache

import tiktoken

from app.services.parsing import PageText

ENCODING = "cl100k_base"

# Defaults match the AWS Bedrock Knowledge Bases console for hierarchical chunking.
DEFAULT_PARENT_TOKENS = 1500
DEFAULT_CHILD_TOKENS = 300
DEFAULT_CHILD_OVERLAP_TOKENS = 60

# A token is rarely longer than this many characters; it bounds how much text
# is measured when looking for a window, so long documents stay fast.
_MAX_CHARS_PER_TOKEN = 10

TokenCounter = Callable[[str], int]

# Natural break points, best first. A cut is placed right after the match.
_BREAKS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\n\n"),  # paragraph
    re.compile(r"[.!?][\"')\]]*\s"),  # end of sentence (optionally after a closing quote/bracket)
    re.compile(r"\n"),  # line
    re.compile(r"[;:,]\s"),  # clause
    re.compile(r"\s"),  # word
)

_INLINE_SPACE = re.compile(r"[ \t\f\v\xa0]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")

# Heading patterns, tried on each line. A heading is short and does not end
# like a sentence; see _heading_level.
_MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+\S")
_NUMBERED_HEADING = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){0,4})\.?\s+[A-Za-z]")
_KEYWORD_HEADING = re.compile(
    r"^(chapter|section|part|article|appendix)\s+([0-9]{1,3}|[ivxlc]{1,6}|[a-z])\b",
    re.IGNORECASE,
)
_HEADING_MAX_CHARS = 80
_HEADING_MAX_WORDS = 12


@lru_cache(maxsize=1)
def _encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING)


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text, disallowed_special=())) if text else 0


def clean_text(text: str) -> str:
    """Tidy whitespace while keeping paragraph and line structure.

    Keeps "\\n\\n" (paragraph) and "\\n" (line) so they can serve as break
    points and so headings stay on their own line.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_INLINE_SPACE.sub(" ", line).strip() for line in text.split("\n")]
    return _MANY_NEWLINES.sub("\n\n", "\n".join(lines)).strip()


# --- document text and page map ------------------------------------------------


@dataclass
class DocumentText:
    """All pages of a document as one text, plus where each page starts."""

    text: str
    page_offsets: list[int] = field(default_factory=list)  # start offset of each page
    page_numbers: list[int | None] = field(default_factory=list)

    def pages_for(self, start: int, end: int) -> tuple[int | None, int | None]:
        """First and last page of the span [start, end)."""
        if not self.page_offsets or end <= start:
            return None, None
        first = bisect.bisect_right(self.page_offsets, start) - 1
        last = bisect.bisect_right(self.page_offsets, end - 1) - 1
        return self.page_numbers[max(first, 0)], self.page_numbers[max(last, 0)]


def build_document_text(pages: list[PageText]) -> DocumentText:
    """Clean each page and join them with a line break.

    A line break (not a blank line) joins pages so that a sentence running onto
    the next page does not look like a paragraph break to the splitter.
    """
    document = DocumentText(text="")
    parts: list[str] = []
    offset = 0
    for page in pages:
        text = clean_text(page.text)
        if not text:
            continue
        if parts:
            parts.append("\n")
            offset += 1
        document.page_offsets.append(offset)
        document.page_numbers.append(page.page)
        parts.append(text)
        offset += len(text)
    document.text = "".join(parts)
    return document


# --- sections -------------------------------------------------------------------


@dataclass
class Section:
    start: int
    end: int
    level: int  # 0 for text before the first heading
    heading_path: str | None


def _heading_level(line: str) -> int | None:
    """The heading level of a line, or None if it is not a heading."""
    markdown = _MARKDOWN_HEADING.match(line)
    if markdown:
        return len(markdown.group(1))
    if len(line) > _HEADING_MAX_CHARS or len(line.split()) > _HEADING_MAX_WORDS:
        return None
    if line[-1] in ".,;:!?":  # reads like a sentence or list item, not a title
        return None
    numbered = _NUMBERED_HEADING.match(line)
    if numbered:
        return numbered.group(1).count(".") + 1
    if _KEYWORD_HEADING.match(line):
        return 1
    return None


def find_sections(text: str) -> list[Section]:
    """Split the document text at heading lines.

    Text before the first heading becomes a section of its own (level 0).
    """
    starts: list[tuple[int, int, str]] = []  # (offset, level, heading text)
    offset = 0
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped:
            level = _heading_level(stripped)
            if level is not None:
                starts.append((offset, level, stripped.lstrip("#").strip()))
        offset += len(line) + 1

    sections: list[Section] = []
    if not starts or starts[0][0] > 0:
        first_end = starts[0][0] if starts else len(text)
        if text[:first_end].strip():
            sections.append(Section(0, first_end, 0, None))

    path: list[tuple[int, str]] = []  # open headings: (level, text)
    for position, (start, level, heading) in enumerate(starts):
        while path and path[-1][0] >= level:
            path.pop()
        path.append((level, heading))
        end = starts[position + 1][0] if position + 1 < len(starts) else len(text)
        sections.append(Section(start, end, level, " > ".join(h for _, h in path)))
    return sections


# --- splitting a span ----------------------------------------------------------


def _skip_whitespace(text: str, position: int, end: int) -> int:
    while position < end and text[position].isspace():
        position += 1
    return position


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    start = _skip_whitespace(text, start, end)
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _window_end(text: str, start: int, end: int, max_tokens: int, counter: TokenCounter) -> int:
    """The furthest position p (start < p <= end) with text[start:p] within max_tokens."""
    limit = min(end, start + max_tokens * _MAX_CHARS_PER_TOKEN)
    if counter(text[start:limit]) <= max_tokens:
        return limit
    low, high = start + 1, limit  # text[start:low] always fits (one character)
    while low < high:  # binary search for the last position that still fits
        middle = (low + high + 1) // 2
        if counter(text[start:middle]) <= max_tokens:
            low = middle
        else:
            high = middle - 1
    return low


def _find_cut(text: str, start: int, window_end: int) -> int:
    """Best place to end a chunk that starts at ``start`` and may reach ``window_end``.

    Never cuts in the first half of the window, so chunks stay reasonably full.
    """
    search_from = start + max(1, (window_end - start) // 2)
    for pattern in _BREAKS:
        last_cut = None
        for match in pattern.finditer(text, search_from, window_end):
            last_cut = match.end()
        if last_cut is not None:
            return last_cut
    return window_end  # no break anywhere: cut mid-word at the limit


def _overlap_start(
    text: str, cut: int, overlap_tokens: int, previous_start: int, counter: TokenCounter
) -> int:
    """Where the next chunk starts: about ``overlap_tokens`` before the cut,
    moved forward to the start of a word so the overlap never begins mid-word."""
    if overlap_tokens <= 0:
        return cut
    low = max(previous_start + 1, cut - overlap_tokens * _MAX_CHARS_PER_TOKEN)
    high = cut
    while low < high:  # binary search for the earliest start that still fits
        middle = (low + high) // 2
        if counter(text[middle:cut]) <= overlap_tokens:
            high = middle
        else:
            low = middle + 1
    position = low
    if position > 0 and not text[position - 1].isspace():
        while position < cut and not text[position].isspace():
            position += 1
    return position if position < cut else cut


def split_spans(
    text: str,
    max_tokens: int,
    overlap_tokens: int = 0,
    *,
    start: int = 0,
    end: int | None = None,
    counter: TokenCounter = count_tokens,
) -> list[tuple[int, int]]:
    """Split text[start:end] into (start, end) spans of at most ``max_tokens``.

    Consecutive spans share about ``overlap_tokens`` tokens. Spans are trimmed
    of surrounding whitespace, never empty, and always move forward.
    """
    if max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    if not 0 <= overlap_tokens < max_tokens:
        raise ValueError("overlap_tokens must be >= 0 and less than max_tokens")
    end = len(text) if end is None else end

    spans: list[tuple[int, int]] = []
    position = _skip_whitespace(text, start, end)
    while position < end:
        window_end = _window_end(text, position, end, max_tokens, counter)
        cut = end if window_end >= end else _find_cut(text, position, window_end)
        span_start, span_end = _trim(text, position, cut)
        if span_end > span_start:
            spans.append((span_start, span_end))
        if cut >= end:
            break
        next_start = _overlap_start(text, cut, overlap_tokens, position, counter)
        position = _skip_whitespace(text, next_start, end)
    return spans


# --- parents and children --------------------------------------------------------


@dataclass
class ChildChunk:
    text: str
    char_start: int  # offsets into the document text
    char_end: int
    page_start: int | None
    page_end: int | None
    chunk_index: int  # position among all children of the document
    index_in_parent: int
    token_count: int
    heading_path: str | None = None  # the section the child starts in


@dataclass
class ParentChunk:
    text: str
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None
    chunk_index: int  # position among all parents of the document
    heading_path: str | None  # every section in the parent, joined with "; "
    source_type: str
    token_count: int
    children: list[ChildChunk] = field(default_factory=list)


@dataclass(frozen=True)
class HierarchicalSettings:
    parent_tokens: int = DEFAULT_PARENT_TOKENS
    child_tokens: int = DEFAULT_CHILD_TOKENS
    child_overlap_tokens: int = DEFAULT_CHILD_OVERLAP_TOKENS

    def __post_init__(self) -> None:
        if self.child_tokens >= self.parent_tokens:
            raise ValueError("child size must be smaller than parent size")
        if not 0 <= self.child_overlap_tokens < self.child_tokens:
            raise ValueError("child overlap must be >= 0 and smaller than child size")


@dataclass
class _ParentSpan:
    start: int
    end: int
    headings: list[str] = field(default_factory=list)

    def add_heading(self, heading_path: str | None) -> None:
        """Record a section; a subsection of an already listed section adds nothing."""
        if not heading_path:
            return
        for listed in self.headings:
            if heading_path == listed or heading_path.startswith(listed + " > "):
                return
        self.headings.append(heading_path)

    @property
    def heading_path(self) -> str | None:
        return "; ".join(self.headings) or None


def _new_span(start: int, end: int, heading_path: str | None) -> _ParentSpan:
    span = _ParentSpan(start, end)
    span.add_heading(heading_path)
    return span


def _parent_spans(
    text: str, sections: list[Section], settings: HierarchicalSettings, counter: TokenCounter
) -> list[_ParentSpan]:
    """Pack sections into parents of at most ``parent_tokens``."""
    spans: list[_ParentSpan] = []
    current: _ParentSpan | None = None
    # The shallowest heading level present counts as "top-level" (chapters).
    top_level = min((section.level for section in sections if section.level > 0), default=1)

    def flush() -> None:
        nonlocal current
        if current is not None and text[current.start : current.end].strip():
            spans.append(current)
        current = None

    for section in sections:
        section_tokens = counter(text[section.start : section.end])
        if section_tokens > settings.parent_tokens:
            # Too big for one parent: split it on its own at natural breaks.
            flush()
            for start, end in split_spans(
                text, settings.parent_tokens, start=section.start, end=section.end, counter=counter
            ):
                spans.append(_new_span(start, end, section.heading_path))
            continue

        if current is not None:
            fits = counter(text[current.start : section.end]) <= settings.parent_tokens
            # A top-level heading starts a new parent, unless the current parent
            # is tiny (a title or a heading with no text yet).
            tiny = counter(text[current.start : current.end]) < settings.child_tokens
            if fits and (section.level != top_level or tiny):
                current.end = section.end
                current.add_heading(section.heading_path)
                continue
            flush()
        current = _new_span(section.start, section.end, section.heading_path)
    flush()
    return spans


def hierarchical_chunk_pages(
    pages: list[PageText],
    settings: HierarchicalSettings,
    *,
    counter: TokenCounter = count_tokens,
) -> list[ParentChunk]:
    """Chunk one document's pages into parents, each holding its children."""
    document = build_document_text(pages)
    text = document.text
    if not text:
        return []
    source_type = pages[0].source_type if pages else "txt"

    sections = find_sections(text)
    section_starts = [section.start for section in sections]

    def section_at(offset: int) -> str | None:
        index = bisect.bisect_right(section_starts, offset) - 1
        return sections[index].heading_path if index >= 0 else None

    parents: list[ParentChunk] = []
    child_counter = 0
    for span in _parent_spans(text, sections, settings, counter):
        parent_start, parent_end = _trim(text, span.start, span.end)
        if parent_end <= parent_start:
            continue
        page_start, page_end = document.pages_for(parent_start, parent_end)
        parent_text = text[parent_start:parent_end]
        parent = ParentChunk(
            text=parent_text,
            char_start=parent_start,
            char_end=parent_end,
            page_start=page_start,
            page_end=page_end,
            chunk_index=len(parents),
            heading_path=span.heading_path,
            source_type=source_type,
            token_count=counter(parent_text),
        )
        child_spans = split_spans(
            text,
            settings.child_tokens,
            settings.child_overlap_tokens,
            start=parent_start,
            end=parent_end,
            counter=counter,
        )
        for position, (child_start, child_end) in enumerate(child_spans):
            child_text = text[child_start:child_end]
            child_page_start, child_page_end = document.pages_for(child_start, child_end)
            parent.children.append(
                ChildChunk(
                    text=child_text,
                    char_start=child_start,
                    char_end=child_end,
                    page_start=child_page_start,
                    page_end=child_page_end,
                    chunk_index=child_counter,
                    index_in_parent=position,
                    token_count=counter(child_text),
                    heading_path=section_at(child_start),
                )
            )
            child_counter += 1
        parents.append(parent)
    return parents
