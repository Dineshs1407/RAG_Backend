"""One Markdown file per document (document.md), page by page.

Every page 1..page_count gets its own section, also an empty one, so a 5-page
upload gives a 5-page Markdown file:

    <!-- page 1 of 5 -->

    # Annual Report 2026
    ## 1. Introduction
    ...

    *Page 1 of 5*

    ---

    <!-- page 2 of 5 -->
    ...

Tables are written inline where they appeared. Images are linked with a path
relative to document.md (images/image_01_p4.png), so the file shows its images
both in the storage folder and through the API's /markdown + /images routes.
"""

import re

from ingestion.extraction import Extraction, RawBlock

STARTS_WITH_TABLE_NO = re.compile(r"^(table|tbl\.?)\s*\d+", re.IGNORECASE)

PAGE_MARKER = "<!-- page {page} of {total} -->"


def _heading(block: RawBlock) -> str:
    # title -> "#", heading level 1 -> "##", level 2 -> "###" ... (max 6)
    hashes = "#" * min((block.level or 0) + 1, 6)
    return f"{hashes} {block.text}"


def _table(table) -> str:
    if table.caption and STARTS_WITH_TABLE_NO.match(table.caption):
        title = f"**{table.caption}**"          # caption already says "Table 1: ..."
    elif table.caption:
        title = f"**Table {table.table_no}: {table.caption}**"
    else:
        title = f"**Table {table.table_no}**"
    return f"{title}\n\n{table.markdown}"


def _image(image, link: str | None) -> str:
    label = image.caption or f"Image {image.image_no}"
    parts = [f"![{label}]({link})" if link else f"*[{label}: no image data]*"]
    if image.caption:
        parts.append(f"*{image.caption}*")
    if image.description:
        parts.append(f"Description: {image.description}")
    if image.text:
        parts.append("Text in image:\n\n" + "\n".join(f"> {line}" for line in image.text.splitlines()))
    return "\n\n".join(parts)


def _block(block: RawBlock, tables: dict, images: dict, image_links: dict) -> str:
    if block.type in ("title", "heading"):
        return _heading(block)
    if block.type == "table_ref":
        return _table(tables[block.ref_no])
    if block.type == "image_ref":
        return _image(images[block.ref_no], image_links.get(block.ref_no))
    if block.type == "list_item":
        return f"- {block.text}"
    if block.type == "code":
        return f"```\n{block.text}\n```"
    if block.type == "formula":
        return f"$$ {block.text} $$"
    if block.type == "footnote":
        return f"<sub>{block.text}</sub>"
    return block.text


def build_markdown(extraction: Extraction, image_links: dict[int, str]) -> str:
    """image_links: image_no -> link relative to document.md."""
    total = extraction.page_count
    tables = {t.table_no: t for t in extraction.tables}
    images = {i.image_no: i for i in extraction.images}
    by_page: dict[int, list[str]] = {p: [] for p in range(1, total + 1)}
    for block in extraction.blocks:
        by_page[block.page].append(_block(block, tables, images, image_links))

    sections = []
    for page in range(1, total + 1):
        body = "\n\n".join(by_page[page]) or "*(no text on this page)*"
        sections.append(f"{PAGE_MARKER.format(page=page, total=total)}\n\n{body}\n\n*Page {page} of {total}*")
    return "\n\n---\n\n".join(sections) + "\n"
