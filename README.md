# Knowledge Chat Backend

FastAPI service for knowledge bases, Neon S3 uploads, Qdrant training, and Bedrock chat (Titan embeddings + Ergo-1.0).

## Setup

```bash
cd RAG_Backend
cp .env.example .env   # fill secrets
uv sync
uv run --env-file .env main.py
```

`uv sync` reads `pyproject.toml` and `uv.lock` and installs the GPU build for the machine you pulled onto:

- **Windows:** CUDA 13.2 PyTorch (`torch` and `torchvision` from the `cu132` index). Needs an NVIDIA driver new enough for CUDA 13.2.
- **Mac (Apple Silicon):** PyTorch with Metal, plus `mlx-vlm` so SmolDocling and SmolVLM run on the GPU.
- **Linux:** the PyPI CUDA build of PyTorch.

Use `uv sync`, not `pip install`. Pip ignores the Windows CUDA index and installs a CPU-only torch.

`main.py` also loads `.env` from the backend root, so `uv run main.py` works too.

Health: `GET http://127.0.0.1:8000/health`

### Local services instead of Neon / Qdrant Cloud

`docker-compose.dev.yml` runs Postgres, Qdrant and MinIO (S3) locally; see the
"local" values in `.env.example`. Only Bedrock still needs real credentials.

```bash
docker compose -f docker-compose.dev.yml up -d
```

### Database migrations

The schema is managed with Alembic (`migrations/`). The API applies pending
migrations on startup unless `AUTO_MIGRATE=false`; to run them yourself:

```bash
uv run alembic upgrade head
```

A database created by older versions (tables made by `create_all`) upgrades in
place: the baseline revision only creates tables that are missing.

### Tests

The tests drop every table after each test, so they need a dedicated database
whose name contains `test` (CI provides one):

```bash
docker exec rag_backend-postgres-1 psql -U rag -d rag -c "CREATE DATABASE test_rag"
TEST_DATABASE_URL=postgresql+asyncpg://rag:rag@127.0.0.1:5433/test_rag uv run pytest
```

## Chunking

`POST /knowledge-bases/{id}/retrain` takes a `chunking_method`. All sizes are
tokens (tiktoken `cl100k_base`).

| Method | Settings (default) | What is searched | What the model sees |
|---|---|---|---|
| `fixed` | `chunk_size`, `chunk_overlap` (512 / 50) | each chunk | the matching chunks |
| `recursive` | `chunk_size`, `chunk_overlap` (512 / 50) | each chunk | the matching chunks |
| `hierarchical` | `parent_chunk_tokens`, `child_chunk_tokens`, `child_overlap_tokens` (1500 / 300 / 60, like AWS Bedrock Knowledge Bases) | small child chunks | the parent chunk around each match |

Fixed and recursive chunks stay within one PDF page. Hierarchical chunking is
implemented from scratch in `app/services/hierarchical_chunking.py`:

- Pages are read one by one and joined into one text with a page map; chunks
  may run across a page break and record `page`/`page_end`.
- Lines that look like headings ("3.2 Refunds", "Section 4", "# Title") split
  the text into sections. Parents follow the sections: small sections are
  packed together up to the parent size, a top-level heading (the shallowest
  heading level in the document) starts a new parent, and an oversized
  section is split at the best natural breaks
  (paragraph, sentence, line, clause, word).
- Children are cut from each parent with overlap and never cross it.

## Storage and index versions

- Postgres `chunks` is the source of truth for chunk text (parents, children
  and fixed chunks). Qdrant stores only vectors of searchable chunks, with the
  chunk id as point id and a small payload (ids, page, level).
- Each training run writes its own Qdrant collection (`kb_<id>_run_<run>`).
  Chat searches the alias `kb_<id>`, which moves to the new collection only when
  the run succeeds; then the old collection and chunk rows are deleted. A failed
  run leaves the current index untouched, and chat keeps working during a run.
- Only one run per knowledge base can be pending/running (409 otherwise).
- Training runs inside the API process. On startup, runs left unfinished by a
  previous process are marked failed. This assumes a single API process; with
  several workers, move training to a job queue first.
- Indexes built before this change (text in the Qdrant payload) keep working
  until the knowledge base is retrained.

## Auth notes

- S3 uses Neon object-storage keys in `.env`
- Postgres uses Neon `DATABASE_URL` (`postgresql+asyncpg://…`)
- Bedrock accepts `BEDROCK_API_KEY` or `AWS_BEARER_TOKEN_BEDROCK` (and can use local AWS credentials for `InvokeModel`)

## Main routes

- `GET/POST /knowledge-bases`
- `POST /knowledge-bases/{id}/documents`
- `POST /knowledge-bases/{id}/retrain`
- `GET /knowledge-bases/{id}/training-runs`
- `GET /training-runs/{id}`
- `GET /training-runs/{id}/chunks?level=parent|child|leaf` (inspect chunks of the active run)
- `POST /knowledge-bases/{id}/chats`
- `POST /chats/{thread_id}/messages`
