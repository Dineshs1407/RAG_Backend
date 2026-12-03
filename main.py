"""Run the Knowledge Chat API.

From RAG_Backend:

    uv run --env-file .env main.py
    uv run main.py
"""

from pathlib import Path

import uvicorn
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def main() -> None:
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        reload_dirs=[str(ROOT)],
    )


if __name__ == "__main__":
    main()
