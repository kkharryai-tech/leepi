"""Tests for SectionTypeRegistry (Part 2).

Verifies self-describing section type registry with backward compatibility.
"""

import threading
from concurrent.futures import ThreadPoolExecutor

from app.features.agents.core.structured_output import (
    REQUIRED_DATA_KEYS,
    SECTION_TYPES,
    SectionTypeDef,
    SectionTypeRegistry,
    section_registry,
)


class TestSectionTypeDef:
    """Test SectionTypeDef dataclass."""

    def test_create_basic(self) -> None:
        td = SectionTypeDef(name="test", required_keys=("a", "b"))
        assert td.name == "test"
        assert td.required_keys == ("a", "b")
        assert td.prompt_hint == ""
        assert td.default_data == {}
        assert td.countable_key == ""

    def test_frozen(self) -> None:
        td = SectionTypeDef(name="test")
        try:
            td.name = "changed"  # type: ignore
            assert False, "Should be frozen"
        except AttributeError:
            pass


class TestSectionTypeRegistry:
    """Test registry operations."""

    def test_register_and_lookup(self) -> None:
        reg = SectionTypeRegistry()
        td = SectionTypeDef(name="custom", required_keys=("x",))
        reg.register(td)
        assert reg.is_known("custom")
        assert reg.get("custom") is td

    def test_unknown_type(self) -> None:
        reg = SectionTypeRegistry()
        assert not reg.is_known("nonexistent")
        assert reg.get("nonexistent") is None

    def test_get_required_keys(self) -> None:
        reg = SectionTypeRegistry()
        reg.register(SectionTypeDef(name="kv", required_keys=("items",)))
        assert reg.get_required_keys("kv") == ["items"]
        assert reg.get_required_keys("unknown") == []

    def test_get_default_data(self) -> None:
        reg = SectionTypeRegistry()
        reg.register(SectionTypeDef(name="t", default_data={"items": [], "cols": 2}))
        data = reg.get_default_data("t")
        assert data == {"items": [], "cols": 2}
        # Returned dict should be a copy
        data["items"].append("x")
        assert reg.get_default_data("t") == {"items": [], "cols": 2}

    def test_get_default_data_unknown(self) -> None:
        reg = SectionTypeRegistry()
        assert reg.get_default_data("unknown") == {"content": ""}

    def test_get_countable_key(self) -> None:
        reg = SectionTypeRegistry()
        reg.register(SectionTypeDef(name="fc", countable_key="cards"))
        reg.register(SectionTypeDef(name="hdr"))
        assert reg.get_countable_key("fc") == "cards"
        assert reg.get_countable_key("hdr") == ""
        assert reg.get_countable_key("unknown") == ""

    def test_all_names(self) -> None:
        reg = SectionTypeRegistry()
        reg.register(SectionTypeDef(name="a"))
        reg.register(SectionTypeDef(name="b"))
        names = reg.all_names()
        assert isinstance(names, frozenset)
        assert names == frozenset({"a", "b"})

    def test_generate_type_hints_dict(self) -> None:
        reg = SectionTypeRegistry()
        reg.register(SectionTypeDef(name="x", prompt_hint="hint_x"))
        reg.register(SectionTypeDef(name="y", prompt_hint=""))
        hints = reg.generate_type_hints_dict()
        assert hints == {"x": "hint_x"}  # Empty hints excluded

    def test_thread_safety(self) -> None:
        reg = SectionTypeRegistry()
        errors: list[str] = []

        def register_type(i: int) -> None:
            try:
                reg.register(SectionTypeDef(name=f"type_{i}"))
            except Exception as e:
                errors.append(str(e))

        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(register_type, i) for i in range(100)]
            for f in futures:
                f.result()

        assert len(errors) == 0
        assert len(reg.all_names()) == 100


class TestBuiltinRegistry:
    """Test the module-level singleton registry."""

    def test_all_15_types_registered(self) -> None:
        expected = {
            "header", "text", "key_value", "table", "metric", "list",
            "alert", "checklist", "timeline", "flashcard", "quiz",
            "citation", "chart_bar", "chart_pie", "chart_line",
        }
        assert section_registry.all_names() == expected

    def test_backward_compat_section_types(self) -> None:
        """SECTION_TYPES frozenset derived from registry matches old value."""
        assert isinstance(SECTION_TYPES, frozenset)
        assert len(SECTION_TYPES) == 15
        assert "flashcard" in SECTION_TYPES
        assert "chart_line" in SECTION_TYPES

    def test_backward_compat_required_data_keys(self) -> None:
        """REQUIRED_DATA_KEYS dict derived from registry matches old values."""
        assert REQUIRED_DATA_KEYS["key_value"] == ["items"]
        assert REQUIRED_DATA_KEYS["table"] == ["headers", "rows"]
        assert REQUIRED_DATA_KEYS["flashcard"] == ["cards"]
        assert REQUIRED_DATA_KEYS["quiz"] == ["questions"]
        assert REQUIRED_DATA_KEYS["metric"] == ["value", "label"]

    def test_flashcard_has_countable_key(self) -> None:
        assert section_registry.get_countable_key("flashcard") == "cards"

    def test_quiz_has_countable_key(self) -> None:
        assert section_registry.get_countable_key("quiz") == "questions"

    def test_timeline_has_countable_key(self) -> None:
        assert section_registry.get_countable_key("timeline") == "events"

    def test_header_has_no_countable_key(self) -> None:
        assert section_registry.get_countable_key("header") == ""

    def test_all_types_have_prompt_hints(self) -> None:
        hints = section_registry.generate_type_hints_dict()
        assert len(hints) == 15
        for name in section_registry.all_names():
            assert name in hints, f"Missing prompt hint for {name}"

    def test_all_types_have_default_data(self) -> None:
        for name in section_registry.all_names():
            data = section_registry.get_default_data(name)
            assert isinstance(data, dict), f"No default data for {name}"
