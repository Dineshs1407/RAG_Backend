# Knowledge Chat Backend

FastAPI service for knowledge bases, Neon S3 uploads, Qdrant training, and Bedrock chat (Titan embeddings + Ergo-1.0).

## Setup

```bash
cd RAG_Backend
cp .env.example .env   # fill secrets
uv sync                # or: pip install -e .
uv run --env-file .env main.py
```

`main.py` also loads `.env` from the backend root, so `uv run main.py` works too.

Health: `GET http://127.0.0.1:8000/health`

## Auth notes

- S3 uses Neon object-storage keys in `.env`
- Postgres uses Neon `DATABASE_URL` (`postgresql+asyncpg://…`)
- Bedrock accepts `BEDROCK_API_KEY` or `AWS_BEARER_TOKEN_BEDROCK` (and can use local AWS credentials for `InvokeModel`)

## Main routes

- `GET/POST /knowledge-bases`
- `POST /knowledge-bases/{id}/documents`
- `POST /knowledge-bases/{id}/retrain`
- `GET /training-runs/{id}`
- `POST /knowledge-bases/{id}/chats`
- `POST /chats/{thread_id}/messages`
