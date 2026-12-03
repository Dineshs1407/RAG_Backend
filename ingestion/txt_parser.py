"""TXT parsing (no Docling needed: plain text has no layout, tables or images).

Pages come from normalize.split_txt_pages. Inside a page, blank lines split
paragraphs. A short line is treated as a heading when it looks like one:
  "1. Introduction" / "2.3 Scope"  -> level = number of numeric parts (1, 2)
  "# Title" / "## Sub" (markdown)   -> level = number of #
  "INTRODUCTION" (all caps)         -> level 1
"""

import re

from ingestion.extraction import Extraction, RawBlock, SectionTracker

NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(\S.*)$")
MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(\S.*)$")
MAX_HEADING_CHARS = 80


def heading_level(line: str) -> int | None:
    line = line.strip()
    if not line or len(line) > MAX_HEADING_CHARS or line.endswith((".", ",", ";", ":")):
        return None
    if m := MARKDOWN_HEADING.match(line):
        return len(m.group(1))
    if m := NUMBERED_HEADING.match(line):
        return len(m.group(1).split("."))
    letters = [c for c in line if c.isalpha()]
    if len(letters) >= 3 and all(c.isupper() for c in letters) and len(line.split()) <= 8:
        return 1
    return None


def parse_txt(pages: list[str]) -> Extraction:
    extraction = Extraction(page_count=len(pages))
    tracker = SectionTracker()

    for page_no, page_text in enumerate(pages, start=1):
        paragraphs = re.split(r"\n\s*\n", page_text)
        for para in paragraphs:
            lines = [ln.rstrip() for ln in para.split("\n") if ln.strip()]
            if not lines:
                continue
            # A heading is often directly followed by text with no blank line.
            level = heading_level(lines[0])
            if level is not None:
                heading = lines[0].strip().lstrip("#").strip()
                tracker.push(level, heading)
                extraction.blocks.append(
                    RawBlock(page=page_no, type="heading", text=heading, level=level,
                             section_path=tracker.path)
                )
                lines = lines[1:]
            if lines:
                extraction.blocks.append(
                    RawBlock(page=page_no, type="paragraph", text=" ".join(ln.strip() for ln in lines),
                             section_path=tracker.path)
                )
    return extraction
