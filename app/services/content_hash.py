"""SHA-256 of raw upload bytes, used to reject exact filename+content duplicates."""

import hashlib


def sha256_hex(content: bytes) -> str:
    """Return a content hash in the form ``sha256:<hex>``."""
    digest = hashlib.sha256(content).hexdigest()
    return f"sha256:{digest}"
