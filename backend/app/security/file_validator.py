"""Magic bytes file validation.

Checks that uploaded file content matches the claimed extension by inspecting
the first bytes (magic number / file signature). Text-based formats and
unknown extensions bypass the check.
"""

from typing import Dict, List, Tuple

# Map extension → list of (offset, expected_bytes) signatures.
# Multiple entries = any match is valid (e.g. GIF87a or GIF89a).
MAGIC_SIGNATURES: Dict[str, List[Tuple[int, bytes]]] = {
    # Documents
    ".pdf": [(0, b"%PDF")],
    ".docx": [(0, b"PK\x03\x04")],
    ".xlsx": [(0, b"PK\x03\x04")],
    ".pptx": [(0, b"PK\x03\x04")],
    ".doc": [(0, b"\xd0\xcf\x11\xe0")],
    ".xls": [(0, b"\xd0\xcf\x11\xe0")],
    ".ppt": [(0, b"\xd0\xcf\x11\xe0")],
    # Images
    ".png": [(0, b"\x89PNG")],
    ".jpg": [(0, b"\xff\xd8\xff")],
    ".jpeg": [(0, b"\xff\xd8\xff")],
    ".gif": [(0, b"GIF87a"), (0, b"GIF89a")],
    ".webp": [(8, b"WEBP")],
    # Audio
    ".mp3": [(0, b"ID3"), (0, b"\xff\xfb"), (0, b"\xff\xf3")],
    ".wav": [(0, b"RIFF")],
    ".ogg": [(0, b"OggS")],
    ".flac": [(0, b"fLaC")],
    # Video
    ".mp4": [(4, b"ftyp")],
    ".mov": [(4, b"ftyp")],
}

# Extensions that are text-based — skip magic bytes check.
TEXT_EXTENSIONS = {".txt", ".csv", ".json", ".md", ".html", ".htm", ".xml", ".yaml", ".yml", ".log"}


def validate_file_magic(content: bytes, extension: str) -> tuple[bool, str]:
    """
    Check that the first bytes of content match the expected format for the extension.

    Text-based formats and unknown extensions bypass the check (return valid).

    Args:
        content: Raw file bytes
        extension: File extension including dot (e.g. ".pdf")

    Returns:
        Tuple of (is_valid, error_message). Empty string on success.
    """
    ext = extension.lower()

    # Text files and unknown extensions bypass
    if ext in TEXT_EXTENSIONS or ext not in MAGIC_SIGNATURES or ext == "":
        return True, ""

    signatures = MAGIC_SIGNATURES[ext]

    for offset, expected in signatures:
        end = offset + len(expected)
        if len(content) >= end and content[offset:end] == expected:
            return True, ""

    return False, f"File content does not match {ext} format"
