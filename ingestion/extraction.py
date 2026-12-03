"""In-memory result of parsing, shared by the Docling parser and the TXT parser.

The pipeline turns this into files + parsed.json. Keeping parsers free of any
storage code means each parser can be tested on its own.
"""

import re
from dataclasses import dataclass, field

# "1. Intro" / "2.3 Scope" / "4.1.2 Detail": the numbers give the heading level.
NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(\S.*)$")


def numbering_level(text: str) -> int | None:
    """Level from a heading's own numbering: "1. Intro" -> 1, "2.3 Scope" -> 2.
    None when the heading is not numbered."""
    m = NUMBERED_HEADING.match(text.strip())
    return len(m.group(1).split(".")) if m else None


@dataclass
class RawBlock:
    page: int
    type: str                    # see contract.BlockType
    text: str
    level: int | None = None
    section_path: list[str] = field(default_factory=list)
    ref_no: int | None = None


@dataclass
class RawTable:
    table_no: int
    page: int
    markdown: str
    csv: str | None
    num_rows: int
    num_cols: int
    caption: str | None
    section_path: list[str]


@dataclass
class RawImage:
    image_no: int
    page: int
    png: bytes | None
    caption: str | None
    section_path: list[str]
    description: str | None = None
    text: str | None = None      # text found inside the image (e.g. a table drawn as a picture)


@dataclass
class Extraction:
    page_count: int
    page_sizes: dict[int, tuple[float, float]] = field(default_factory=dict)
    blocks: list[RawBlock] = field(default_factory=list)
    tables: list[RawTable] = field(default_factory=list)
    images: list[RawImage] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class SectionTracker:
    """Keeps the stack of headings above the current position.

    Seeing a heading of level L removes every heading of level >= L, then
    pushes the new one. Example:
        "1 Intro"(1) -> ["1 Intro"]
        "1.1 Scope"(2) -> ["1 Intro", "1.1 Scope"]
        "2 Finance"(1) -> ["2 Finance"]
    The title is level 0, so it stays at the top of every path.
    """

    def __init__(self) -> None:
        self._stack: list[tuple[int, str]] = []

    def push(self, level: int, text: str) -> None:
        while self._stack and self._stack[-1][0] >= level:
            self._stack.pop()
        self._stack.append((level, text))

    @property
    def path(self) -> list[str]:
        return [text for _, text in self._stack]
