import pytest

from ingestion.validation import OLE_MAGIC, ValidationError, validate_upload

MB = 1024 * 1024


def test_rejects_unknown_extension():
    with pytest.raises(ValidationError, match="not allowed"):
        validate_upload("photo.png", b"x", 10 * MB)


def test_rejects_empty_file():
    with pytest.raises(ValidationError, match="empty"):
        validate_upload("a.txt", b"", 10 * MB)


def test_rejects_over_10mb_with_413():
    with pytest.raises(ValidationError) as err:
        validate_upload("a.txt", b"a" * (10 * MB + 1), 10 * MB)
    assert err.value.status_code == 413


def test_accepts_exactly_10mb():
    assert validate_upload("a.txt", b"a" * (10 * MB), 10 * MB) == "txt"


def test_rejects_fake_pdf():
    with pytest.raises(ValidationError, match="not a PDF"):
        validate_upload("a.pdf", b"MZ\x90\x00 this is an exe", 10 * MB)


def test_rejects_fake_docx():
    with pytest.raises(ValidationError, match="not a DOCX"):
        validate_upload("a.docx", b"plain text", 10 * MB)


def test_accepts_doc_magic():
    assert validate_upload("old.doc", OLE_MAGIC + b"\x00" * 100, 10 * MB) == "doc"


def test_rejects_binary_txt():
    with pytest.raises(ValidationError, match="binary"):
        validate_upload("a.txt", b"abc\x00def", 10 * MB)


def test_extension_is_case_insensitive():
    assert validate_upload("NOTES.TXT", b"hello", 10 * MB) == "txt"


def test_accepts_utf16_txt_with_bom():
    # Windows Notepad "Unicode" files are UTF-16: full of zero bytes, but text.
    assert validate_upload("a.txt", "Hello world".encode("utf-16"), 10 * MB) == "txt"


def test_upload_limit_cannot_be_raised_above_10mb(monkeypatch):
    from pydantic import ValidationError as SettingsError

    from ingestion.config import Settings

    monkeypatch.setenv("MAX_UPLOAD_MB", "20")
    with pytest.raises(SettingsError):
        Settings()


def test_zero_txt_lines_per_page_is_refused(monkeypatch):
    from pydantic import ValidationError as SettingsError

    from ingestion.config import Settings

    monkeypatch.setenv("TXT_LINES_PER_PAGE", "0")
    with pytest.raises(SettingsError):
        Settings()
