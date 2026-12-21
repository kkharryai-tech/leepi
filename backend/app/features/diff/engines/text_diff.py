"""
Text diff engine using Python's difflib.

Provides line-level and character-level diff capabilities.
"""

import difflib
import html
import json
import re
from typing import Dict, Any, Optional, List, Tuple

from app.features.diff.schemas import DiffOptions, DiffFormat


class TextDiffEngine:
    """
    Text diff engine using difflib.

    Supports:
    - Line-level diff
    - Character-level diff
    - Multiple output formats (unified, side-by-side, HTML, JSON)
    - Whitespace/case normalization
    """

    # Null bytes indicate binary content
    BINARY_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

    def __init__(self):
        """Initialize the text diff engine."""
        pass

    def _is_binary(self, text: str) -> bool:
        """Check if text contains binary content."""
        return bool(self.BINARY_PATTERN.search(text))

    def _normalize_line_endings(self, text: str) -> str:
        """Normalize line endings to Unix style."""
        # Convert CRLF to LF, then CR to LF
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")
        return text

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace in text."""
        lines = text.split("\n")
        normalized = []
        for line in lines:
            # Collapse multiple spaces to single space
            line = re.sub(r"[ \t]+", " ", line)
            # Strip trailing whitespace
            line = line.rstrip()
            normalized.append(line)
        return "\n".join(normalized)

    def _preprocess(self, text: str, options: DiffOptions) -> str:
        """Preprocess text according to options."""
        if options.normalize_line_endings:
            text = self._normalize_line_endings(text)

        if options.ignore_whitespace:
            text = self._normalize_whitespace(text)

        if options.ignore_case:
            text = text.lower()

        return text

    def diff(
        self,
        original: str,
        modified: str,
        options: Optional[DiffOptions] = None,
    ) -> Dict[str, Any]:
        """
        Compute diff between two texts.

        Args:
            original: Original text content
            modified: Modified text content
            options: Diff options

        Returns:
            Dict with diff results

        Raises:
            ValueError: If content appears to be binary
        """
        if options is None:
            options = DiffOptions()

        # Check for binary content
        if self._is_binary(original):
            raise ValueError("Original text contains binary content")
        if self._is_binary(modified):
            raise ValueError("Modified text contains binary content")

        # Preprocess texts
        original_processed = self._preprocess(original, options)
        modified_processed = self._preprocess(modified, options)

        # Handle empty texts
        if not original_processed and not modified_processed:
            return {
                "diff_output": "",
                "additions": 0,
                "deletions": 0,
                "modifications": 0,
                "similarity_score": 1.0,
                "changes": [],
            }

        # Split into lines
        original_lines = original_processed.splitlines(keepends=True)
        modified_lines = modified_processed.splitlines(keepends=True)

        # Compute diff
        diff_result = self._compute_diff(
            original_lines,
            modified_lines,
            options,
        )

        # Format output
        diff_output = self._format_output(
            original_lines,
            modified_lines,
            diff_result["opcodes"],
            options,
        )

        # Calculate similarity
        similarity = self._calculate_similarity(original_processed, modified_processed)

        return {
            "diff_output": diff_output,
            "additions": diff_result["additions"],
            "deletions": diff_result["deletions"],
            "modifications": diff_result["modifications"],
            "similarity_score": similarity,
            "changes": diff_result.get("changes", []),
        }

    def _compute_diff(
        self,
        original_lines: List[str],
        modified_lines: List[str],
        options: DiffOptions,
    ) -> Dict[str, Any]:
        """Compute the actual diff using SequenceMatcher."""
        matcher = difflib.SequenceMatcher(None, original_lines, modified_lines)
        opcodes = matcher.get_opcodes()

        additions = 0
        deletions = 0
        modifications = 0
        changes = []

        for tag, i1, i2, j1, j2 in opcodes:
            if tag == "insert":
                # Lines were added
                additions += j2 - j1
                for idx, line_idx in enumerate(range(j1, j2)):
                    changes.append({
                        "change_type": "addition",
                        "line_number": line_idx + 1,
                        "content": modified_lines[line_idx].rstrip("\n"),
                    })

            elif tag == "delete":
                # Lines were removed
                deletions += i2 - i1
                for idx, line_idx in enumerate(range(i1, i2)):
                    changes.append({
                        "change_type": "deletion",
                        "line_number": line_idx + 1,
                        "content": original_lines[line_idx].rstrip("\n"),
                    })

            elif tag == "replace":
                # Lines were modified
                orig_count = i2 - i1
                mod_count = j2 - j1

                # Count as modifications for overlapping lines
                min_count = min(orig_count, mod_count)
                modifications += min_count

                # Additional lines are additions or deletions
                if mod_count > orig_count:
                    additions += mod_count - orig_count
                elif orig_count > mod_count:
                    deletions += orig_count - mod_count

                for idx in range(min_count):
                    orig_line = original_lines[i1 + idx].rstrip("\n") if i1 + idx < len(original_lines) else ""
                    mod_line = modified_lines[j1 + idx].rstrip("\n") if j1 + idx < len(modified_lines) else ""
                    changes.append({
                        "change_type": "modification",
                        "line_number": j1 + idx + 1,
                        "original_content": orig_line,
                        "modified_content": mod_line,
                    })

                # Add any extra additions
                for idx in range(min_count, mod_count):
                    changes.append({
                        "change_type": "addition",
                        "line_number": j1 + idx + 1,
                        "content": modified_lines[j1 + idx].rstrip("\n"),
                    })

                # Add any extra deletions
                for idx in range(min_count, orig_count):
                    changes.append({
                        "change_type": "deletion",
                        "line_number": i1 + idx + 1,
                        "content": original_lines[i1 + idx].rstrip("\n"),
                    })

        return {
            "opcodes": opcodes,
            "additions": additions,
            "deletions": deletions,
            "modifications": modifications,
            "changes": changes,
        }

    def _format_output(
        self,
        original_lines: List[str],
        modified_lines: List[str],
        opcodes: List[Tuple],
        options: DiffOptions,
    ) -> str:
        """Format the diff output according to options."""
        if options.output_format == DiffFormat.UNIFIED:
            return self._format_unified(original_lines, modified_lines, options)
        elif options.output_format == DiffFormat.SIDE_BY_SIDE:
            return self._format_side_by_side(original_lines, modified_lines, opcodes)
        elif options.output_format == DiffFormat.HTML:
            return self._format_html(original_lines, modified_lines, options)
        elif options.output_format == DiffFormat.JSON:
            return self._format_json(original_lines, modified_lines, opcodes)
        else:
            return self._format_unified(original_lines, modified_lines, options)

    def _format_unified(
        self,
        original_lines: List[str],
        modified_lines: List[str],
        options: DiffOptions,
    ) -> str:
        """Format as unified diff."""
        diff = difflib.unified_diff(
            original_lines,
            modified_lines,
            fromfile="original",
            tofile="modified",
            lineterm="",
            n=options.context_lines,
        )
        return "\n".join(diff)

    def _format_side_by_side(
        self,
        original_lines: List[str],
        modified_lines: List[str],
        opcodes: List[Tuple],
    ) -> str:
        """Format as side-by-side comparison."""
        output = []
        output.append(f"{'ORIGINAL':<40} | {'MODIFIED':<40}")
        output.append("-" * 82)

        for tag, i1, i2, j1, j2 in opcodes:
            if tag == "equal":
                for i in range(i2 - i1):
                    orig = original_lines[i1 + i].rstrip("\n")[:38]
                    mod = modified_lines[j1 + i].rstrip("\n")[:38]
                    output.append(f"  {orig:<38} | {mod:<38}")

            elif tag == "replace":
                max_lines = max(i2 - i1, j2 - j1)
                for i in range(max_lines):
                    orig = ""
                    mod = ""
                    if i1 + i < i2:
                        orig = original_lines[i1 + i].rstrip("\n")[:38]
                    if j1 + i < j2:
                        mod = modified_lines[j1 + i].rstrip("\n")[:38]
                    output.append(f"! {orig:<38} | {mod:<38}")

            elif tag == "delete":
                for i in range(i2 - i1):
                    orig = original_lines[i1 + i].rstrip("\n")[:38]
                    output.append(f"- {orig:<38} | {'':38}")

            elif tag == "insert":
                for i in range(j2 - j1):
                    mod = modified_lines[j1 + i].rstrip("\n")[:38]
                    output.append(f"+ {'':38} | {mod:<38}")

        return "\n".join(output)

    def _format_html(
        self,
        original_lines: List[str],
        modified_lines: List[str],
        options: DiffOptions,
    ) -> str:
        """Format as HTML with syntax highlighting."""
        differ = difflib.HtmlDiff()
        return differ.make_table(
            original_lines,
            modified_lines,
            fromdesc="Original",
            todesc="Modified",
            context=True,
            numlines=options.context_lines,
        )

    def _format_json(
        self,
        original_lines: List[str],
        modified_lines: List[str],
        opcodes: List[Tuple],
    ) -> str:
        """Format as JSON structure."""
        changes = []

        for tag, i1, i2, j1, j2 in opcodes:
            if tag == "equal":
                continue

            change = {
                "type": tag,
                "original_range": [i1, i2],
                "modified_range": [j1, j2],
            }

            if tag in ("delete", "replace"):
                change["original_lines"] = [
                    line.rstrip("\n") for line in original_lines[i1:i2]
                ]

            if tag in ("insert", "replace"):
                change["modified_lines"] = [
                    line.rstrip("\n") for line in modified_lines[j1:j2]
                ]

            changes.append(change)

        return json.dumps({"changes": changes}, indent=2)

    def _calculate_similarity(self, original: str, modified: str) -> float:
        """Calculate similarity ratio between two texts."""
        if not original and not modified:
            return 1.0

        matcher = difflib.SequenceMatcher(None, original, modified)
        return matcher.ratio()

    def get_character_diff(
        self,
        original_line: str,
        modified_line: str,
    ) -> Dict[str, Any]:
        """
        Get character-level diff for a single line.

        Returns details about what characters changed.
        """
        matcher = difflib.SequenceMatcher(None, original_line, modified_line)
        opcodes = matcher.get_opcodes()

        changes = []
        for tag, i1, i2, j1, j2 in opcodes:
            if tag != "equal":
                changes.append({
                    "type": tag,
                    "original_range": [i1, i2],
                    "modified_range": [j1, j2],
                    "original_text": original_line[i1:i2],
                    "modified_text": modified_line[j1:j2],
                })

        return {
            "original": original_line,
            "modified": modified_line,
            "changes": changes,
            "similarity": matcher.ratio(),
        }
