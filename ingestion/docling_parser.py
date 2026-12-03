"""Step 3 + 5: run Docling on the normalized PDF and split it into 3 streams.

Docling gives a DoclingDocument: a tree of items in reading order. Every item
has `prov` (provenance) with the `page_no` it came from. We walk the items once:

    SectionHeader / Title -> heading block, update the heading stack
    Text / ListItem / ...  -> paragraph block
    Table                  -> RawTable (markdown + csv)  + a "table_ref" block
    Picture                -> RawImage (PNG crop + any text inside it) + an "image_ref" block
    PageHeader / Footer    -> dropped (repeated on every page, pure noise)
    Caption                -> attached to its table/picture, not a paragraph

Heading levels: Docling reports every PDF heading as level 1, so the heading's
own numbering decides the level when it has one ("2.3 Scope" -> level 2).

We only use Docling to *read* the document; we do not use Docling's chunkers.
Chunking is done by hand by Dev B from parsed.json.
"""

import io
import logging
import re
from functools import lru_cache

from ingestion.config import get_settings
from ingestion.extraction import (
    Extraction,
    RawBlock,
    RawImage,
    RawTable,
    SectionTracker,
    numbering_level,
)

logger = logging.getLogger(__name__)


@lru_cache
def get_converter():
    """Build the Docling converter once. Loading its layout + table models
    takes seconds, so we never build one per request."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    settings = get_settings()
    opts = PdfPipelineOptions()
    opts.do_ocr = settings.docling_do_ocr                  # scanned pages -> text
    opts.do_table_structure = True                         # real rows/columns, not flat text
    opts.table_structure_options.mode = TableFormerMode.ACCURATE
    opts.table_structure_options.do_cell_matching = True
    opts.generate_picture_images = True                    # keep image crops
    opts.images_scale = settings.docling_images_scale

    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def convert_pdf(pdf_bytes: bytes, name: str = "document.pdf"):
    from docling.datamodel.base_models import DocumentStream

    result = get_converter().convert(DocumentStream(name=name, stream=io.BytesIO(pdf_bytes)))
    return result.document


def _page_of(item, fallback: int) -> int:
    prov = getattr(item, "prov", None)
    return prov[0].page_no if prov else fallback


def _pages_of(item) -> list[int]:
    return sorted({p.page_no for p in (getattr(item, "prov", None) or [])})


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


# Docling does not always link a caption to its table/figure (e.g. when the
# caption is plain body text). Fallback: "Table N ..." right BEFORE a table, or
# "Figure N ..." right AFTER a picture, on the same page, is its caption.
TABLE_CAPTION = re.compile(r"^(table|tbl\.?)\s*\d+", re.IGNORECASE)
FIGURE_CAPTION = re.compile(r"^(figure|fig\.?|image|chart)\s*\d+", re.IGNORECASE)


def _take_caption_before_table(extraction: Extraction, page: int) -> str | None:
    if not extraction.blocks:
        return None
    last = extraction.blocks[-1]
    if last.type == "paragraph" and last.page == page and TABLE_CAPTION.match(last.text):
        extraction.blocks.pop()
        return last.text
    return None


def _attach_caption_after_image(extraction: Extraction, page: int, text: str) -> bool:
    if not (extraction.blocks and extraction.images and FIGURE_CAPTION.match(text)):
        return False
    last, image = extraction.blocks[-1], extraction.images[-1]
    if last.type != "image_ref" or last.page != page or image.caption:
        return False
    image.caption = text
    last.text = f"[Image {image.image_no} on page {page}: {text}]"
    return True


def _table_csv(table, doc) -> str | None:
    try:
        try:
            df = table.export_to_dataframe(doc=doc)
        except TypeError:  # older docling-core has no `doc` argument
            df = table.export_to_dataframe()
        return df.to_csv(index=False)
    except Exception:  # noqa: BLE001 - csv is a nice-to-have, markdown is the main output
        logger.warning("Could not export table to CSV", exc_info=True)
        return None


def _table_markdown(table, doc) -> str:
    try:
        return table.export_to_markdown(doc=doc)
    except TypeError:
        return table.export_to_markdown()


def _image_png(picture, doc) -> bytes | None:
    image = picture.get_image(doc)
    if image is None:
        return None
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _picture_text(picture, doc, skip_refs: set[str]) -> str | None:
    """Text Docling found INSIDE a picture, laid out as rows ("a | b | c").

    Docling sometimes labels a plain grid table as a picture. Its cell text is
    then only reachable as children of the picture; without this it is lost.
    """
    from docling_core.types.doc import TextItem

    cells: list[tuple[float, float, float, str]] = []  # top, bottom, left, text
    for child, _ in doc.iterate_items(root=picture, traverse_pictures=True):
        if child.self_ref == picture.self_ref or child.self_ref in skip_refs:
            continue
        if not isinstance(child, TextItem) or not (text := _clean(child.text)):
            continue
        if child.prov:
            prov = child.prov[0]
            box = prov.bbox.to_top_left_origin(doc.pages[prov.page_no].size.height)
            cells.append((box.t, box.b, box.l, text))
        else:
            cells.append((0.0, 0.0, 0.0, text))
    if not cells:
        return None

    # A cell joins the current row when its vertical middle is inside that row.
    rows: list[dict] = []
    for top, bottom, left, text in sorted(cells, key=lambda c: (c[0], c[2])):
        middle = (top + bottom) / 2
        if rows and rows[-1]["top"] <= middle <= rows[-1]["bottom"]:
            rows[-1]["cells"].append((left, text))
        else:
            rows.append({"top": top, "bottom": bottom, "cells": [(left, text)]})
    return "\n".join(" | ".join(t for _, t in sorted(r["cells"])) for r in rows)


NUMBER_MARKER = re.compile(r"^\d+(?:\.\d+)*\.?$")


def _numbered_heading_from_list(item, doc, text: str) -> str | None:
    """A Word heading "2. Allowances" often comes back as a one-item numbered
    list ("2." + "Allowances"). Return "2. Allowances" when it looks like that:
    numeric marker, the only item in its list, short, no closing punctuation."""
    marker = (getattr(item, "marker", None) or "").strip()
    if not (getattr(item, "enumerated", False) and NUMBER_MARKER.match(marker)):
        return None
    parent = item.parent.resolve(doc) if item.parent else None
    if parent is None or len(parent.children) != 1:
        return None
    if len(text) > 80 or text.endswith((".", ",", ";", ":")):
        return None
    return f"{marker} {text}"


def _find_title(doc):
    """The document title: the highest text on page 1, when Docling calls it a
    title or an unnumbered heading. Docling's reading order sometimes puts a
    centred title after the first sections, so we look at position instead."""
    from docling_core.types.doc import DocItemLabel, TextItem

    top_item, top_y = None, None
    for item, _ in doc.iterate_items(page_no=1):
        if not isinstance(item, TextItem) or not item.prov or not _clean(item.text):
            continue
        prov = item.prov[0]
        y = prov.bbox.to_top_left_origin(doc.pages[prov.page_no].size.height).t
        if top_y is None or y < top_y:
            top_item, top_y = item, y
    if top_item is None or top_item.label not in (DocItemLabel.TITLE, DocItemLabel.SECTION_HEADER):
        return None
    return top_item if numbering_level(_clean(top_item.text)) is None else None


def extract_from_docling(doc) -> Extraction:
    from docling_core.types.doc import DocItemLabel, PictureItem, TableItem, TextItem

    settings = get_settings()
    extraction = Extraction(page_count=doc.num_pages())
    for page_no, page in doc.pages.items():
        extraction.page_sizes[page_no] = (page.size.width, page.size.height)

    # Captions belong to their table/picture; remember them so we skip them in the text stream.
    caption_refs: set[str] = set()
    for item, _ in doc.iterate_items():
        if isinstance(item, (TableItem, PictureItem)):
            caption_refs.update(ref.cref for ref in item.captions)

    noise = {DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER} if settings.drop_page_headers_footers else set()
    # Docling puts page headers/footers in the "furniture" layer, which
    # iterate_items skips by default. Ask for it only if we want to keep them.
    layers = None
    if not settings.drop_page_headers_footers:
        from docling_core.types.doc import ContentLayer

        layers = {ContentLayer.BODY, ContentLayer.FURNITURE}

    tracker = SectionTracker()
    last_page = 1

    title = _find_title(doc)
    if title is not None:
        tracker.push(0, _clean(title.text))
        extraction.blocks.append(RawBlock(page=1, type="title", level=0, text=_clean(title.text),
                                          section_path=tracker.path))

    for item, _ in doc.iterate_items(included_content_layers=layers):
        page = _page_of(item, last_page)
        last_page = page

        if isinstance(item, TableItem):
            table_no = len(extraction.tables) + 1
            pages = _pages_of(item)
            if len(pages) > 1:
                extraction.warnings.append(
                    f"Table {table_no} spans pages {pages[0]}-{pages[-1]}; stored under page {pages[0]}"
                )
            caption = _clean(item.caption_text(doc)) or _take_caption_before_table(extraction, page)
            extraction.tables.append(
                RawTable(
                    table_no=table_no,
                    page=page,
                    markdown=_table_markdown(item, doc),
                    csv=_table_csv(item, doc),
                    num_rows=item.data.num_rows,
                    num_cols=item.data.num_cols,
                    caption=caption,
                    section_path=tracker.path,
                )
            )
            extraction.blocks.append(
                RawBlock(page=page, type="table_ref", ref_no=table_no, section_path=tracker.path,
                         text=f"[Table {table_no} on page {page}{': ' + caption if caption else ''}]")
            )
            continue

        if isinstance(item, PictureItem):
            image_no = len(extraction.images) + 1
            caption = _clean(item.caption_text(doc)) or None
            inner_text = _picture_text(item, doc, caption_refs)
            png = _image_png(item, doc)
            if png is None:
                extraction.warnings.append(f"Image {image_no} on page {page}: no image data")
            extraction.images.append(
                RawImage(image_no=image_no, page=page, png=png, caption=caption,
                         section_path=tracker.path, text=inner_text)
            )
            extraction.blocks.append(
                RawBlock(page=page, type="image_ref", ref_no=image_no, section_path=tracker.path,
                         text=f"[Image {image_no} on page {page}{': ' + caption if caption else ''}]")
            )
            continue

        if not isinstance(item, TextItem):
            continue  # groups, key-value areas, forms: nothing to index as text
        if item.label in noise or item.self_ref in caption_refs:
            continue
        if title is not None and item.self_ref == title.self_ref:  # already emitted first
            continue
        text = _clean(item.text)
        if not text or _attach_caption_after_image(extraction, page, text):
            continue

        label = item.label
        if label == DocItemLabel.LIST_ITEM and (heading := _numbered_heading_from_list(item, doc, text)):
            label, text = DocItemLabel.SECTION_HEADER, heading
        if label == DocItemLabel.TITLE:
            tracker.push(0, text)
            extraction.blocks.append(RawBlock(page=page, type="title", level=0, text=text,
                                              section_path=tracker.path))
        elif label == DocItemLabel.SECTION_HEADER:
            level = numbering_level(text) or max(int(getattr(item, "level", 1) or 1), 1)
            tracker.push(level, text)
            extraction.blocks.append(RawBlock(page=page, type="heading", level=level, text=text,
                                              section_path=tracker.path))
        else:
            block_type = {
                DocItemLabel.LIST_ITEM: "list_item",
                DocItemLabel.CODE: "code",
                DocItemLabel.FORMULA: "formula",
                DocItemLabel.FOOTNOTE: "footnote",
            }.get(label, "paragraph")
            extraction.blocks.append(RawBlock(page=page, type=block_type, text=text,
                                              section_path=tracker.path))

    return extraction
