import pytest

from ingestion.config import get_settings
from ingestion.storage import get_storage


@pytest.fixture(autouse=True)
def local_storage(tmp_path, monkeypatch):
    """Every test writes into its own temp folder, never to S3."""
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("IMAGE_DESCRIPTION_MODEL", "")
    get_settings.cache_clear()
    get_storage.cache_clear()
    yield tmp_path / "storage"
    get_settings.cache_clear()
    get_storage.cache_clear()
