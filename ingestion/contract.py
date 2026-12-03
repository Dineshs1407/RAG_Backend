"""The parsed.json contract between Dev A (ingestion) and Dev B (chunking).

Dev A produces exactly this shape; Dev B only reads this shape. If either side
needs a change, bump CONTRACT_VERSION and agree on it together.

Rules the contract guarantees:
- `pages` has exactly `page_count` entries, numbered 1..page_count (a 5-page
  upload gives 5 pages, even if a page has no text).
- Every text block, table and image carries the real source `page`.
- `text_blocks` are in reading order (`order` 1..N). Where a table or image
  appeared, a `table_ref` / `image_ref` block marks the spot.
- Tables and images are NOT inside the text; they are in their own lists and
  their own files, so Dev B can emit them as chunks after the text chunks.
- `document.md` (markdown_s3_key) is the whole document as ONE Markdown file:
  exactly page_count page sections, each opened by `<!-- page N of M -->`,
  tables inline, images linked as `images/image_NN_pP.png`.

1.1 (additive, 1.0 readers keep working): ImageInfo.text, markdown_s3_key.
"""

from typing import Literal

from pydantic import BaseModel, Field

CONTRACT_VERSION = "1.1"

SourceType = Literal["pdf", "doc", "docx", "txt"]
BlockType = Literal[
    "title",        # document title (level 0)
    "heading",      # section heading (level 1, 2, 3 ...)
    "paragraph",
    "list_item",
    "code",
    "formula",
    "footnote",
    "table_ref",    # placeholder: "a table was here"
    "image_ref",    # placeholder: "an image was here"
]


class PageInfo(BaseModel):
    page_no: int
    width: float | None = None
    height: float | None = None
    char_count: int = 0
    table_nos: list[int] = Field(default_factory=list)
    image_nos: list[int] = Field(default_factory=list)
    text_s3_key: str | None = None      # text/page_001.txt


class TextBlock(BaseModel):
    order: int                          # reading order across the whole document
    page: int
    type: BlockType
    level: int | None = None            # only for title (0) / heading (1..n)
    text: str
    section_path: list[str] = Field(default_factory=list)  # headings above this block
    ref_no: int | None = None           # table_no / image_no for *_ref blocks


class TableInfo(BaseModel):
    table_no: int                       # 1..n in reading order
    page: int
    caption: str | None = None
    markdown: str
    num_rows: int
    num_cols: int
    section_path: list[str] = Field(default_factory=list)
    s3_key: str                         # tables/table_01_p2.md
    csv_s3_key: str | None = None       # tables/table_01_p2.csv


class ImageInfo(BaseModel):
    image_no: int                       # 1..n in reading order
    page: int
    caption: str | None = None
    description: str | None = None      # from a vision model, if enabled
    text: str | None = None             # text found inside the image, rows as "a | b | c"
    section_path: list[str] = Field(default_factory=list)
    s3_key: str | None = None           # images/image_01_p4.png
    text_s3_key: str                    # images/image_01_p4.txt (caption + description)


class ParsedDocument(BaseModel):
    contract_version: str = CONTRACT_VERSION
    knowledge_base_id: str
    document_id: str
    filename: str
    source_type: SourceType
    page_count: int                     # pages in the normalized PDF == Docling pages
    source_page_count: int | None       # pages the original file claims (None if unknown)
    pages: list[PageInfo]
    text_blocks: list[TextBlock]
    tables: list[TableInfo]
    images: list[ImageInfo]
    markdown_s3_key: str | None = None  # document.md: the whole document, page by page
    warnings: list[str] = Field(default_factory=list)


class Manifest(BaseModel):
    """Small status file for the UI / backend: what happened to this upload."""

    knowledge_base_id: str
    document_id: str
    filename: str
    source_type: SourceType
    size_bytes: int
    status: Literal["processing", "parsed", "failed"]
    error: str | None = None
    page_count: int | None = None
    source_page_count: int | None = None
    text_block_count: int = 0
    table_count: int = 0
    image_count: int = 0
    original_s3_key: str
    normalized_s3_key: str | None = None
    parsed_s3_key: str | None = None
    markdown_s3_key: str | None = None
    warnings: list[str] = Field(default_factory=list)
    started_at: str
    finished_at: str | None = None
