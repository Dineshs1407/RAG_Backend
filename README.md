# Hierarchical RAG – Ingestion & Parsing (Dev A)

Takes an uploaded **PDF / DOC / DOCX / TXT (≤ 10 MB)**, keeps its **real page
numbers**, and splits it into three separate streams: **text, tables, images**.
The output is `parsed.json`, the contract that Dev B's hierarchical chunker reads.

```
Upload ─► 1 Validate ─► 2 Normalize ─► 3 Docling ─► 4 Page check ─► 5 Split ─► 6 Save
          ext, ≤10MB,    PDF: as is     layout,      Docling pages   text       original/
          magic bytes,   DOC/DOCX:      tables,      == PDF pages,   tables     normalized.pdf
          not encrypted  LibreOffice    images,      else FAIL       images     text/page_NNN.txt
                         → PDF          OCR                                     tables/*.md,*.csv
                         TXT: \f or                                             images/*.png,*.txt
                         N lines/page                                           parsed.json
                                                                                manifest.json
```

## Setup

```bash
cd ~/Documents/hierarchical_rag
python3.12 -m venv .venv            # Docling needs Python 3.11–3.13
.venv/bin/pip install -e ".[dev]"
cp .env.example .env
brew install --cask libreoffice     # needed for DOC / DOCX only
```

## Run

```bash
# one file from the command line (writes to ./storage)
.venv/bin/python -m ingestion.cli samples/sample_5pages.pdf

# HTTP API
.venv/bin/uvicorn ingestion.api:app --reload --port 8001
curl -F "file=@samples/sample_5pages.pdf" \
     http://127.0.0.1:8001/knowledge-bases/<kb-uuid>/documents        # 202, status=processing
curl http://127.0.0.1:8001/knowledge-bases/<kb-uuid>/documents/<id>   # poll until parsed
curl http://127.0.0.1:8001/knowledge-bases/<kb-uuid>/documents/<id>/parsed

# tests (the Docling test takes ~30 s; the first run also downloads models)
.venv/bin/pytest -q
```

## Files

| File | What it does |
|---|---|
| `ingestion/contract.py` | **The parsed.json schema shared with Dev B.** Change it only together. |
| `ingestion/validation.py` | Step 1: extension, 10 MB limit, magic bytes, encrypted/corrupt PDF |
| `ingestion/normalize.py` | Step 2: LibreOffice DOC/DOCX → PDF, TXT page split, page counts |
| `ingestion/docling_parser.py` | Steps 3+5: Docling → text blocks (with heading path), tables, images |
| `ingestion/txt_parser.py` | TXT → text blocks with simple heading detection (no Docling) |
| `ingestion/extraction.py` | In-memory result + `SectionTracker` (heading stack → `section_path`) |
| `ingestion/pipeline.py` | Steps 4+6: page check, save every artifact, `parsed.json`, `manifest.json` |
| `ingestion/storage.py` | Local folder or S3, same keys either way |
| `ingestion/image_describer.py` | Optional Bedrock vision description of images |
| `ingestion/api.py` / `cli.py` | Upload API (streams + stops at 10 MB) / command line |
| `samples/sample_5pages.parsed.json` | **Real output for Dev B to develop against** |

## Key decisions

- **Everything with layout becomes a PDF first.** A DOCX has no pages until it is
  rendered, so Docling's DOCX reader gives no page numbers. Rendering to PDF
  gives every block a real page, the same way for all formats.
- **Page count is enforced.** If Docling sees a different number of pages than
  the PDF has, parsing fails instead of indexing wrong page numbers. For DOCX,
  Word's own count (`docProps/app.xml`) is compared too; a difference (Word vs
  LibreOffice layout) is a *warning* in the manifest.
- **Every page gets a text file**, also empty ones: 5 pages in = 5 pages out.
- **Tables and images are separate files**, never extra pages (extra pages would
  break the page numbers). The text keeps a `table_ref` / `image_ref` placeholder
  where they were, so Dev B can emit text chunks first, then tables, then images.
- **Captions:** taken from Docling; fallback is a "Table N…" line right before a
  table or a "Figure N…" line right after an image.
- **Upload returns 202 immediately**; Docling runs in the background (seconds per page).
- Docling is used only to *read* the document. Chunking is done manually by Dev B.

## Integrating into RAG_Backend later

Add to the `Document` model: `page_count`, `normalized_s3_key`, `parsed_s3_key`,
`parse_error`, and the status `parsed` between `uploaded` and `indexed`. The
training job then reads `parsed.json` instead of calling pypdf.

## Known limits

- TXT pages are logical (form feed, else 50 lines), not printed pages.
- DOCX page breaks may differ slightly from MS Word (LibreOffice renders them).
- A table spanning two pages is stored under its first page (a warning is added).
- In the API, parsing runs as a FastAPI background task: fine for a PoC. For
  production, move `parse_document()` to a queue worker (Celery, SQS, etc.).
