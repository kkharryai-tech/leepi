"""Input validation and sanitization utilities."""

import re
import unicodedata
from typing import Optional

# Configuration constants
MAX_QUERY_LENGTH = 4000
MAX_MESSAGE_LENGTH = 10000
MAX_SESSION_NAME_LENGTH = 100
MAX_FILENAME_LENGTH = 255
MIN_QUERY_LENGTH = 1

# Character filtering patterns
CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
EXCESSIVE_WHITESPACE = re.compile(r"\s{10,}")


class InputSanitizer:
    """Centralized input sanitization utilities."""

    @staticmethod
    def sanitize_text(text: str, max_length: int = MAX_QUERY_LENGTH) -> str:
        """
        Sanitize text input.

        - Normalize unicode to NFC form
        - Remove control characters (except newlines and tabs)
        - Collapse excessive whitespace
        - Truncate to max length
        """
        if not text:
            return ""

        # Normalize unicode to NFC form
        text = unicodedata.normalize("NFC", text)

        # Remove control characters (except newlines and tabs)
        text = CONTROL_CHAR_PATTERN.sub("", text)

        # Collapse excessive whitespace (10+ consecutive whitespace chars)
        text = EXCESSIVE_WHITESPACE.sub(" ", text)

        # Truncate to max length
        text = text[:max_length]

        return text.strip()

    @staticmethod
    def validate_encoding(text: str) -> bool:
        """Verify text is valid UTF-8."""
        try:
            text.encode("utf-8").decode("utf-8")
            return True
        except (UnicodeEncodeError, UnicodeDecodeError):
            return False

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        """
        Sanitize filename for safe storage.

        - Remove path separators to prevent path traversal
        - Remove control characters
        - Limit length
        """
        if not filename:
            return "unnamed"

        # Remove path separators
        filename = filename.replace("/", "_").replace("\\", "_")

        # Remove control chars
        filename = CONTROL_CHAR_PATTERN.sub("", filename)

        # Remove potentially dangerous characters
        filename = re.sub(r"[<>:\"|?*]", "_", filename)

        # Limit length while preserving extension
        if "." in filename:
            name, ext = filename.rsplit(".", 1)
            max_name_length = MAX_FILENAME_LENGTH - len(ext) - 1
            name = name[:max_name_length]
            return f"{name}.{ext}"

        return filename[:MAX_FILENAME_LENGTH]

    @staticmethod
    def validate_query_length(query: str) -> tuple[bool, str]:
        """
        Validate query length is within acceptable bounds.

        Returns (is_valid, error_message).
        """
        if not query or len(query.strip()) < MIN_QUERY_LENGTH:
            return False, "Query cannot be empty"

        if len(query) > MAX_QUERY_LENGTH:
            return False, f"Query too long (max {MAX_QUERY_LENGTH} characters)"

        return True, ""


def sanitize_user_input(
    text: str,
    max_length: int = MAX_QUERY_LENGTH,
    validate_length: bool = True,
) -> tuple[str, Optional[str]]:
    """
    Convenience function to sanitize user input.

    Returns (sanitized_text, error_message or None).
    """
    if not InputSanitizer.validate_encoding(text):
        return "", "Invalid character encoding"

    sanitized = InputSanitizer.sanitize_text(text, max_length)

    if validate_length:
        is_valid, error = InputSanitizer.validate_query_length(sanitized)
        if not is_valid:
            return "", error

    return sanitized, None
