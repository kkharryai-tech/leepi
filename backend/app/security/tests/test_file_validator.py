"""Tests for magic bytes file validation."""

import pytest

from app.security.file_validator import validate_file_magic


class TestValidatePDF:
    """PDF magic bytes validation."""

    def test_valid_pdf(self):
        content = b"%PDF-1.4 rest of pdf content"
        is_valid, error = validate_file_magic(content, ".pdf")
        assert is_valid is True
        assert error == ""

    def test_invalid_pdf_actually_png(self):
        content = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".pdf")
        assert is_valid is False
        assert "does not match" in error

    def test_invalid_pdf_random_bytes(self):
        content = b"\x00\x01\x02\x03\x04\x05"
        is_valid, error = validate_file_magic(content, ".pdf")
        assert is_valid is False


class TestValidateOffice:
    """Office format (DOCX/XLSX/PPTX) magic bytes — PK ZIP header."""

    def test_valid_docx(self):
        content = b"PK\x03\x04" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".docx")
        assert is_valid is True

    def test_valid_xlsx(self):
        content = b"PK\x03\x04" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".xlsx")
        assert is_valid is True

    def test_valid_pptx(self):
        content = b"PK\x03\x04" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".pptx")
        assert is_valid is True

    def test_invalid_docx(self):
        content = b"%PDF-1.4 not a docx"
        is_valid, error = validate_file_magic(content, ".docx")
        assert is_valid is False


class TestValidateLegacyOffice:
    """Legacy Office formats (.doc/.xls/.ppt) — OLE2 header."""

    def test_valid_doc(self):
        content = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".doc")
        assert is_valid is True

    def test_invalid_doc(self):
        content = b"PK\x03\x04" + b"\x00" * 100  # ZIP, not OLE2
        is_valid, error = validate_file_magic(content, ".doc")
        assert is_valid is False


class TestValidateImages:
    """Image format magic bytes."""

    def test_valid_png(self):
        content = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".png")
        assert is_valid is True

    def test_valid_jpg(self):
        content = b"\xff\xd8\xff\xe0" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".jpg")
        assert is_valid is True

    def test_valid_jpeg(self):
        content = b"\xff\xd8\xff\xe1" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".jpeg")
        assert is_valid is True

    def test_valid_gif87(self):
        content = b"GIF87a" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".gif")
        assert is_valid is True

    def test_valid_gif89(self):
        content = b"GIF89a" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".gif")
        assert is_valid is True

    def test_valid_webp(self):
        content = b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".webp")
        assert is_valid is True

    def test_invalid_png(self):
        content = b"%PDF-1.4 not a png"
        is_valid, error = validate_file_magic(content, ".png")
        assert is_valid is False


class TestValidateAudio:
    """Audio format magic bytes."""

    def test_valid_mp3_id3(self):
        content = b"ID3\x04\x00" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".mp3")
        assert is_valid is True

    def test_valid_mp3_sync(self):
        content = b"\xff\xfb\x90\x00" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".mp3")
        assert is_valid is True

    def test_valid_wav(self):
        content = b"RIFF\x00\x00\x00\x00WAVEfmt " + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".wav")
        assert is_valid is True

    def test_valid_ogg(self):
        content = b"OggS\x00\x02" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".ogg")
        assert is_valid is True

    def test_valid_flac(self):
        content = b"fLaC\x00\x00" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".flac")
        assert is_valid is True


class TestValidateVideo:
    """Video format magic bytes."""

    def test_valid_mp4(self):
        content = b"\x00\x00\x00\x20ftypisom" + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".mp4")
        assert is_valid is True

    def test_valid_mov(self):
        content = b"\x00\x00\x00\x14ftypqt  " + b"\x00" * 100
        is_valid, error = validate_file_magic(content, ".mov")
        assert is_valid is True


class TestTextFilesBypass:
    """Text-based formats should bypass magic bytes check."""

    def test_txt_bypasses(self):
        content = b"any random text content here"
        is_valid, error = validate_file_magic(content, ".txt")
        assert is_valid is True

    def test_csv_bypasses(self):
        content = b"col1,col2,col3\nval1,val2,val3"
        is_valid, error = validate_file_magic(content, ".csv")
        assert is_valid is True

    def test_json_bypasses(self):
        content = b'{"key": "value"}'
        is_valid, error = validate_file_magic(content, ".json")
        assert is_valid is True

    def test_md_bypasses(self):
        content = b"# Heading\nSome markdown"
        is_valid, error = validate_file_magic(content, ".md")
        assert is_valid is True

    def test_html_bypasses(self):
        content = b"<html><body>hello</body></html>"
        is_valid, error = validate_file_magic(content, ".html")
        assert is_valid is True


class TestEdgeCases:
    """Edge cases and boundary conditions."""

    def test_empty_content(self):
        is_valid, error = validate_file_magic(b"", ".pdf")
        assert is_valid is False
        assert "too small" in error.lower() or "does not match" in error.lower()

    def test_content_too_short(self):
        is_valid, error = validate_file_magic(b"\x89P", ".png")
        assert is_valid is False

    def test_unknown_extension_bypasses(self):
        content = b"whatever content"
        is_valid, error = validate_file_magic(content, ".xyz")
        assert is_valid is True

    def test_extension_case_insensitive(self):
        content = b"%PDF-1.4 rest of pdf"
        is_valid, error = validate_file_magic(content, ".PDF")
        assert is_valid is True

    def test_no_extension(self):
        content = b"any content"
        is_valid, error = validate_file_magic(content, "")
        assert is_valid is True
