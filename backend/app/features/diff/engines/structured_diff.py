"""
Structured diff engine for JSON and XML content.

Provides structural comparison of JSON and XML documents.
"""

import json
import xml.etree.ElementTree as ET
from typing import Dict, Any, List, Optional, Union


class StructuredDiffEngine:
    """
    Structured diff engine for JSON and XML.

    Compares structured data and identifies changes at the path level.
    """

    def __init__(self):
        """Initialize the structured diff engine."""
        pass

    def diff(
        self,
        original: str,
        modified: str,
        content_type: str = "json",
    ) -> Dict[str, Any]:
        """
        Compute diff between two structured documents.

        Args:
            original: Original content
            modified: Modified content
            content_type: Content type ('json' or 'xml')

        Returns:
            Dict containing:
            - changes: List of structural changes
            - statistics: Change statistics

        Raises:
            ValueError: If content is invalid or type unsupported
        """
        if content_type == "json":
            return self._diff_json(original, modified)
        elif content_type == "xml":
            return self._diff_xml(original, modified)
        else:
            raise ValueError(f"Unsupported content type: {content_type}")

    def _diff_json(self, original: str, modified: str) -> Dict[str, Any]:
        """Diff two JSON documents."""
        try:
            orig_data = json.loads(original) if original.strip() else {}
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in original: {e}")

        try:
            mod_data = json.loads(modified) if modified.strip() else {}
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in modified: {e}")

        changes = self._compare_values(orig_data, mod_data, "")
        statistics = self._calculate_statistics(changes)

        return {
            "changes": changes,
            "statistics": statistics,
        }

    def _diff_xml(self, original: str, modified: str) -> Dict[str, Any]:
        """Diff two XML documents."""
        try:
            orig_tree = ET.fromstring(original) if original.strip() else None
        except ET.ParseError as e:
            raise ValueError(f"Invalid XML in original: {e}")

        try:
            mod_tree = ET.fromstring(modified) if modified.strip() else None
        except ET.ParseError as e:
            raise ValueError(f"Invalid XML in modified: {e}")

        changes = self._compare_xml_elements(orig_tree, mod_tree, "")
        statistics = self._calculate_statistics(changes)

        return {
            "changes": changes,
            "statistics": statistics,
        }

    def _compare_values(
        self,
        original: Any,
        modified: Any,
        path: str,
    ) -> List[Dict[str, Any]]:
        """Recursively compare two values."""
        changes = []

        # Same value
        if original == modified:
            return changes

        # Different types
        if type(original) != type(modified):
            changes.append({
                "path": path or "/",
                "change_type": "modified",
                "old_value": original,
                "new_value": modified,
            })
            return changes

        # Both are dicts
        if isinstance(original, dict) and isinstance(modified, dict):
            all_keys = set(original.keys()) | set(modified.keys())

            for key in all_keys:
                key_path = f"{path}.{key}" if path else key

                if key not in original:
                    changes.append({
                        "path": key_path,
                        "change_type": "added",
                        "old_value": None,
                        "new_value": modified[key],
                    })
                elif key not in modified:
                    changes.append({
                        "path": key_path,
                        "change_type": "removed",
                        "old_value": original[key],
                        "new_value": None,
                    })
                else:
                    changes.extend(
                        self._compare_values(original[key], modified[key], key_path)
                    )

        # Both are lists
        elif isinstance(original, list) and isinstance(modified, list):
            max_len = max(len(original), len(modified))

            for i in range(max_len):
                index_path = f"{path}[{i}]"

                if i >= len(original):
                    changes.append({
                        "path": index_path,
                        "change_type": "added",
                        "old_value": None,
                        "new_value": modified[i],
                    })
                elif i >= len(modified):
                    changes.append({
                        "path": index_path,
                        "change_type": "removed",
                        "old_value": original[i],
                        "new_value": None,
                    })
                else:
                    changes.extend(
                        self._compare_values(original[i], modified[i], index_path)
                    )

        # Primitive values
        else:
            changes.append({
                "path": path or "/",
                "change_type": "modified",
                "old_value": original,
                "new_value": modified,
            })

        return changes

    def _compare_xml_elements(
        self,
        original: Optional[ET.Element],
        modified: Optional[ET.Element],
        path: str,
    ) -> List[Dict[str, Any]]:
        """Recursively compare two XML elements."""
        changes = []

        # Handle None cases
        if original is None and modified is None:
            return changes

        if original is None:
            changes.append({
                "path": path or "/",
                "change_type": "added",
                "old_value": None,
                "new_value": ET.tostring(modified, encoding="unicode"),
            })
            return changes

        if modified is None:
            changes.append({
                "path": path or "/",
                "change_type": "removed",
                "old_value": ET.tostring(original, encoding="unicode"),
                "new_value": None,
            })
            return changes

        current_path = f"{path}/{original.tag}" if path else f"/{original.tag}"

        # Compare tags
        if original.tag != modified.tag:
            changes.append({
                "path": current_path,
                "change_type": "modified",
                "old_value": f"<{original.tag}>",
                "new_value": f"<{modified.tag}>",
            })
            return changes

        # Compare attributes
        orig_attrib = dict(original.attrib)
        mod_attrib = dict(modified.attrib)
        all_attrs = set(orig_attrib.keys()) | set(mod_attrib.keys())

        for attr in all_attrs:
            attr_path = f"{current_path}/@{attr}"

            if attr not in orig_attrib:
                changes.append({
                    "path": attr_path,
                    "change_type": "added",
                    "old_value": None,
                    "new_value": mod_attrib[attr],
                })
            elif attr not in mod_attrib:
                changes.append({
                    "path": attr_path,
                    "change_type": "removed",
                    "old_value": orig_attrib[attr],
                    "new_value": None,
                })
            elif orig_attrib[attr] != mod_attrib[attr]:
                changes.append({
                    "path": attr_path,
                    "change_type": "modified",
                    "old_value": orig_attrib[attr],
                    "new_value": mod_attrib[attr],
                })

        # Compare text content
        orig_text = (original.text or "").strip()
        mod_text = (modified.text or "").strip()

        if orig_text != mod_text:
            changes.append({
                "path": f"{current_path}/text()",
                "change_type": "modified",
                "old_value": orig_text,
                "new_value": mod_text,
            })

        # Compare children
        orig_children = list(original)
        mod_children = list(modified)

        # Simple comparison by position
        max_children = max(len(orig_children), len(mod_children))

        for i in range(max_children):
            if i >= len(orig_children):
                changes.append({
                    "path": f"{current_path}[{i}]",
                    "change_type": "added",
                    "old_value": None,
                    "new_value": ET.tostring(mod_children[i], encoding="unicode"),
                })
            elif i >= len(mod_children):
                changes.append({
                    "path": f"{current_path}[{i}]",
                    "change_type": "removed",
                    "old_value": ET.tostring(orig_children[i], encoding="unicode"),
                    "new_value": None,
                })
            else:
                changes.extend(
                    self._compare_xml_elements(
                        orig_children[i],
                        mod_children[i],
                        current_path,
                    )
                )

        return changes

    def _calculate_statistics(
        self,
        changes: List[Dict[str, Any]],
    ) -> Dict[str, int]:
        """Calculate statistics from changes."""
        additions = sum(1 for c in changes if c["change_type"] == "added")
        deletions = sum(1 for c in changes if c["change_type"] == "removed")
        modifications = sum(1 for c in changes if c["change_type"] == "modified")

        return {
            "additions": additions,
            "deletions": deletions,
            "modifications": modifications,
            "total_changes": len(changes),
        }
