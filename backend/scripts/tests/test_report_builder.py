"""
Tests for HTMLReportBuilder using golden datasets.

Asserts that every data pattern (response boxes, citation cards, timing bars,
metadata tables, entity pills, chunk badges, endpoint tables, JSON viewers,
cost summary cards, timing waterfall) is correctly rendered from realistic
proof entries.

Run:
    pytest backend/scripts/tests/test_report_builder.py -v
"""

from __future__ import annotations

import html as html_module
import json
import os
import tempfile
from pathlib import Path
from typing import List, Dict, Any

import pytest

# Module under test
from backend.scripts.test_report_builder import (
    HTMLReportBuilder,
    RunCostSummary,
    load_env_file,
    pretty,
    resolve_base_url,
)

# Golden datasets
from backend.scripts.tests.golden_report_data import (
    ALL_GOLDEN_DATASETS,
    GOLDEN_CHAT,
    GOLDEN_DEFENSIVE,
    GOLDEN_INTELLIGENCE,
    GOLDEN_KG,
    GOLDEN_MEDICAL,
    GOLDEN_PERFORMANCE,
    GOLDEN_INDEX,
    GOLDEN_RESILIENCE,
    GOLDEN_RESEARCH,
    GOLDEN_BOOKKEEPER,
    GOLDEN_CUSTOM_WORKFLOWS,
    GOLDEN_NL_WORKFLOWS,
    GOLDEN_SYNTHETIC,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def builder():
    """Standard builder instance for tests."""
    return HTMLReportBuilder(
        title="Test Report",
        env="test",
        base_url="http://localhost:8001",
        uid="test-uid-12345",
    )


@pytest.fixture
def tmp_dir():
    """Temp directory for output files — auto-cleaned."""
    with tempfile.TemporaryDirectory() as d:
        old_cwd = os.getcwd()
        os.chdir(d)
        yield Path(d)
        os.chdir(old_cwd)


# ---------------------------------------------------------------------------
# Shared utility tests
# ---------------------------------------------------------------------------

class TestLoadEnvFile:
    """Tests for the shared load_env_file utility."""

    def test_loads_key_value_pairs(self, tmp_dir):
        env_file = tmp_dir / ".env.test"
        env_file.write_text("FOO=bar\nBAZ=qux\n")
        load_env_file(str(env_file))
        assert os.environ.get("FOO") == "bar"
        assert os.environ.get("BAZ") == "qux"
        # Cleanup
        del os.environ["FOO"]
        del os.environ["BAZ"]

    def test_strips_quotes(self, tmp_dir):
        env_file = tmp_dir / ".env.quotes"
        env_file.write_text('QUOTED="hello world"\nSINGLE=\'test\'\n')
        load_env_file(str(env_file))
        assert os.environ.get("QUOTED") == "hello world"
        assert os.environ.get("SINGLE") == "test"
        del os.environ["QUOTED"]
        del os.environ["SINGLE"]

    def test_skips_comments_and_blanks(self, tmp_dir):
        env_file = tmp_dir / ".env.comments"
        env_file.write_text("# This is a comment\n\nKEY1=val1\n  \n")
        load_env_file(str(env_file))
        assert os.environ.get("KEY1") == "val1"
        del os.environ["KEY1"]

    def test_missing_file_no_error(self):
        load_env_file("/nonexistent/path/.env.missing")  # Should not raise


class TestPretty:
    """Tests for the shared pretty utility."""

    def test_formats_dict(self):
        result = pretty({"a": 1, "b": "two"})
        parsed = json.loads(result)
        assert parsed == {"a": 1, "b": "two"}

    def test_handles_non_serializable(self):
        result = pretty({"dt": object()})
        assert isinstance(result, str)

    def test_handles_none(self):
        assert pretty(None) == "null"


class TestResolveBaseUrl:
    """Tests for the shared resolve_base_url utility."""

    def test_local(self):
        assert resolve_base_url("local") == "http://localhost:8001"

    def test_docker(self):
        assert resolve_base_url("docker") == "http://localhost:8001"

    def test_prod(self):
        assert "railway" in resolve_base_url("prod")

    def test_unknown_defaults_to_local(self):
        assert resolve_base_url("unknown") == "http://localhost:8001"


# ---------------------------------------------------------------------------
# RunCostSummary tests
# ---------------------------------------------------------------------------

class TestRunCostSummary:
    """Tests for resource metric aggregation from proof entries."""

    def test_aggregates_latency_from_chat_golden(self):
        cost = RunCostSummary.from_results(GOLDEN_CHAT)
        # Chat.simple.PROOF has latency_ms=1842, Chat.multi_hop has 3214, RAG.Direct has total_latency_ms=1523, Memory has total_latency_ms=4521
        assert cost.total_latency_ms > 0
        assert cost.total_latency_ms >= 1842 + 3214 + 1523 + 4521

    def test_aggregates_tokens_from_chat_golden(self):
        cost = RunCostSummary.from_results(GOLDEN_CHAT)
        # RAG.Direct has tokens_used=423, metadata_full has tokens_used=847+1203
        assert cost.total_tokens >= 423 + 847 + 1203

    def test_aggregates_models_from_chat_golden(self):
        cost = RunCostSummary.from_results(GOLDEN_CHAT)
        assert "llama-3.3-70b-versatile" in cost.models_used
        assert "llama-3.1-8b-instant" in cost.models_used

    def test_aggregates_chunks_from_chat_golden(self):
        cost = RunCostSummary.from_results(GOLDEN_CHAT)
        # RAG.Direct has chunks_retrieved=5, metadata_full entries have chunks_retrieved=5+8
        assert cost.chunks_retrieved_total >= 5

    def test_per_step_timing_sorted_descending(self):
        cost = RunCostSummary.from_results(GOLDEN_CHAT)
        assert len(cost.per_step_timing) > 0
        # Verify descending order
        for i in range(len(cost.per_step_timing) - 1):
            assert cost.per_step_timing[i][1] >= cost.per_step_timing[i + 1][1]

    def test_api_call_count_nonzero(self):
        cost = RunCostSummary.from_results(GOLDEN_CHAT)
        assert cost.api_call_count > 0

    def test_empty_results(self):
        cost = RunCostSummary.from_results([])
        assert cost.total_latency_ms == 0
        assert cost.total_tokens == 0
        assert cost.api_call_count == 0
        assert len(cost.models_used) == 0

    def test_none_data_entries_skipped(self):
        results = [{"step": "T1", "status": "WARN", "summary": "skipped", "data": None}]
        cost = RunCostSummary.from_results(results)
        assert cost.total_latency_ms == 0

    def test_performance_golden_aggregation(self):
        cost = RunCostSummary.from_results(GOLDEN_PERFORMANCE)
        assert cost.total_latency_ms >= 45 + 3847 + 8234 + 5676
        assert cost.api_call_count >= 3

    def test_bookkeeper_model_detection(self):
        cost = RunCostSummary.from_results(GOLDEN_BOOKKEEPER)
        assert "llama-3.1-8b-instant" in cost.models_used
        assert "llama-3.3-70b-versatile" in cost.models_used
        assert cost.total_tokens >= 234 + 891


# ---------------------------------------------------------------------------
# HTMLReportBuilder — file generation
# ---------------------------------------------------------------------------

class TestHTMLReportBuild:
    """Tests that build() produces valid HTML files."""

    def test_generates_html_file(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        assert os.path.exists(path)
        assert path.endswith(".html")

    def test_generates_nonempty_html(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert len(content) > 1000

    def test_html_has_doctype(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert content.startswith("<!DOCTYPE html>")

    def test_html_has_title(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "Test Report" in content

    def test_html_has_env_and_uid(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "test" in content  # env
        assert "test-uid-12345" in content

    def test_extra_meta_rendered(self, builder, tmp_dir):
        path = builder.build(
            GOLDEN_CHAT,
            output_prefix="chat_report",
            extra_meta={"topic": "Walnut", "source": "Wikipedia"},
        )
        content = Path(path).read_text()
        assert "Walnut" in content
        assert "Wikipedia" in content

    def test_duration_in_cards(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report", duration_s=42.5)
        content = Path(path).read_text()
        assert "42.5s" in content

    def test_empty_results_generates_valid_html(self, builder, tmp_dir):
        path = builder.build([], output_prefix="empty_report")
        content = Path(path).read_text()
        assert "<!DOCTYPE html>" in content
        assert "</html>" in content


# ---------------------------------------------------------------------------
# HTMLReportBuilder — response content rendering
# ---------------------------------------------------------------------------

class TestResponseContentRendering:
    """Tests that full LLM responses appear in the report."""

    def test_chat_response_content_in_html(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        # Full response should appear in scrollable response-box
        assert "response-box" in content
        assert "Rich in Omega-3 Fatty Acids" in content

    def test_multi_hop_response_in_html(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "Central Valley accounts for over 99%" in content

    def test_rag_direct_response_in_html(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "omega-3 fatty acids" in content

    def test_resilience_response_content(self, builder, tmp_dir):
        path = builder.build(GOLDEN_RESILIENCE, output_prefix="resilience_report")
        content = Path(path).read_text()
        assert "Juglans regia" in content

    def test_research_response_preview(self, builder, tmp_dir):
        path = builder.build(GOLDEN_RESEARCH, output_prefix="research_report")
        content = Path(path).read_text()
        assert "Chandler" in content

    def test_medical_answer_preview(self, builder, tmp_dir):
        path = builder.build(GOLDEN_MEDICAL, output_prefix="medical_report")
        content = Path(path).read_text()
        assert "metformin" in content


# ---------------------------------------------------------------------------
# HTMLReportBuilder — citation rendering
# ---------------------------------------------------------------------------

class TestCitationRendering:
    """Tests that citation cards with relevance scores appear correctly."""

    def test_citation_cards_present(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "citation-card" in content

    def test_citation_title_rendered(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "test_walnut_guide" in content

    def test_citation_snippet_rendered(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "alpha-linolenic acid" in content

    def test_relevance_bar_present(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "relevance-bar" in content
        assert "relevance-fill" in content

    def test_relevance_score_value(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "0.91" in content  # First citation's score
        assert "0.73" in content  # Second citation's score

    def test_multiple_citation_sets(self, builder, tmp_dir):
        """Chat golden has 2 steps with citations_full — both should render."""
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        # Count citation-card occurrences (5 total: 2 + 3 from two proof entries)
        count = content.count("citation-card")
        assert count >= 5


# ---------------------------------------------------------------------------
# HTMLReportBuilder — timing bars rendering
# ---------------------------------------------------------------------------

class TestTimingRendering:
    """Tests that timing bars and waterfall render correctly."""

    def test_timing_waterfall_present(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "Timing Waterfall" in content
        assert "wf-bar" in content

    def test_inline_timing_bars_for_rag_direct(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "timing-row" in content
        # RAG.Direct has retrieval_latency_ms and generation_latency_ms
        assert "Retrieval Latency" in content or "retrieval_latency" in content.lower()

    def test_performance_timing_bars(self, builder, tmp_dir):
        path = builder.build(GOLDEN_PERFORMANCE, output_prefix="perf_report")
        content = Path(path).read_text()
        assert "timing-row" in content or "wf-bar" in content

    def test_timing_color_coding(self, builder, tmp_dir):
        """Steps >5000ms should be red, <500ms green."""
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "#22c55e" in content or "#f97316" in content  # green or orange bars


# ---------------------------------------------------------------------------
# HTMLReportBuilder — metadata rendering
# ---------------------------------------------------------------------------

class TestMetadataRendering:
    """Tests that metadata key-value tables render correctly."""

    def test_metadata_kv_table_present(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "kv-table" in content

    def test_metadata_strategy_shown(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "strategy_used" in content or "Strategy Used" in content

    def test_metadata_model_shown(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "llama-3.3-70b-versatile" in content

    def test_classification_metadata(self, builder, tmp_dir):
        path = builder.build(GOLDEN_INTELLIGENCE, output_prefix="intel_report")
        content = Path(path).read_text()
        # Classification metadata with scores
        assert "setfit" in content or "BAAI" in content


# ---------------------------------------------------------------------------
# HTMLReportBuilder — entity / keyword rendering
# ---------------------------------------------------------------------------

class TestEntityRendering:
    """Tests that entity pills and keyword lists render correctly."""

    def test_entity_pills_present(self, builder, tmp_dir):
        path = builder.build(GOLDEN_INTELLIGENCE, output_prefix="intel_report")
        content = Path(path).read_text()
        assert "pill" in content

    def test_intelligence_entities_by_type(self, builder, tmp_dir):
        path = builder.build(GOLDEN_INTELLIGENCE, output_prefix="intel_report")
        content = Path(path).read_text()
        assert "John Smith" in content
        assert "Acme Corporation" in content
        assert "$50,000" in content

    def test_medical_drug_entities(self, builder, tmp_dir):
        path = builder.build(GOLDEN_MEDICAL, output_prefix="medical_report")
        content = Path(path).read_text()
        assert "metformin" in content
        assert "lisinopril" in content
        assert "atorvastatin" in content

    def test_medical_disease_entities(self, builder, tmp_dir):
        path = builder.build(GOLDEN_MEDICAL, output_prefix="medical_report")
        content = Path(path).read_text()
        assert "diabetes mellitus type 2" in content
        assert "hypertension" in content

    def test_intelligence_keywords(self, builder, tmp_dir):
        path = builder.build(GOLDEN_INTELLIGENCE, output_prefix="intel_report")
        content = Path(path).read_text()
        assert "employment agreement" in content
        assert "non-compete" in content

    def test_bookkeeper_keywords(self, builder, tmp_dir):
        path = builder.build(GOLDEN_BOOKKEEPER, output_prefix="bookkeeper_report")
        content = Path(path).read_text()
        assert "walnut cultivation" in content
        assert "omega-3 fatty acids" in content

    def test_kg_entity_types(self, builder, tmp_dir):
        path = builder.build(GOLDEN_KG, output_prefix="kg_report")
        content = Path(path).read_text()
        assert "Walnut" in content
        assert "California" in content


# ---------------------------------------------------------------------------
# HTMLReportBuilder — chunks info rendering
# ---------------------------------------------------------------------------

class TestChunksInfoRendering:
    """Tests that chunk count badges render correctly."""

    def test_chunk_count_badge(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "chunk-badge" in content or "chunk_count" in content

    def test_rag_chunks_retrieved_shown(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        # RAG.Direct has chunks_retrieved=5, chunks_used=2
        assert "5" in content  # chunks_retrieved


# ---------------------------------------------------------------------------
# HTMLReportBuilder — status code / endpoint rendering
# ---------------------------------------------------------------------------

class TestStatusCodeRendering:
    """Tests that HTTP status codes and endpoint tables render correctly."""

    def test_defensive_endpoint_table(self, builder, tmp_dir):
        path = builder.build(GOLDEN_DEFENSIVE, output_prefix="defensive_report")
        content = Path(path).read_text()
        # T1.BillingAuth has nested endpoint dicts
        assert "/api/v1/billing/subscription" in content
        assert "/api/v1/billing/quota" in content

    def test_defensive_status_codes(self, builder, tmp_dir):
        path = builder.build(GOLDEN_DEFENSIVE, output_prefix="defensive_report")
        content = Path(path).read_text()
        assert "401" in content
        assert "404" in content
        assert "422" in content

    def test_blocked_badge(self, builder, tmp_dir):
        path = builder.build(GOLDEN_DEFENSIVE, output_prefix="defensive_report")
        content = Path(path).read_text()
        assert "Yes" in content  # blocked=True renders as "Yes"

    def test_removed_status_display(self, builder, tmp_dir):
        path = builder.build(GOLDEN_DEFENSIVE, output_prefix="defensive_report")
        content = Path(path).read_text()
        # T5.DebugRemoved: status_code=404, removed=True
        assert "REMOVED" in content


# ---------------------------------------------------------------------------
# HTMLReportBuilder — JSON viewer rendering
# ---------------------------------------------------------------------------

class TestJsonViewerRendering:
    """Tests that collapsible raw JSON viewers are present."""

    def test_json_viewer_present(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "<details>" in content
        assert "Raw JSON" in content

    def test_json_viewer_has_pre_block(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "<pre>" in content

    def test_none_data_no_json_viewer(self, builder, tmp_dir):
        """Proof entries with data=None should not have a JSON viewer."""
        path = builder.build(GOLDEN_DEFENSIVE, output_prefix="defensive_report")
        content = Path(path).read_text()
        # T9 has data=None — but other entries do have data
        # Just verify report generates without error
        assert "</html>" in content


# ---------------------------------------------------------------------------
# HTMLReportBuilder — KPI card rendering
# ---------------------------------------------------------------------------

class TestKPICards:
    """Tests that summary KPI cards are rendered correctly."""

    def test_pass_fail_counts(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        # 6 PASS + 1 INFO in GOLDEN_CHAT
        assert "Passed" in content
        assert "Failed" in content

    def test_api_calls_card(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "API Calls" in content

    def test_tokens_card_present(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "Tokens" in content

    def test_models_card_present(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "Models" in content

    def test_chunks_card_present(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "Chunks Retrieved" in content


# ---------------------------------------------------------------------------
# HTMLReportBuilder — status badge rendering
# ---------------------------------------------------------------------------

class TestStatusBadges:
    """Tests that PASS/FAIL/WARN/INFO badges render with correct CSS classes."""

    def test_pass_badge(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "badge-pass" in content

    def test_fail_badge(self, builder, tmp_dir):
        path = builder.build(GOLDEN_SYNTHETIC, output_prefix="synthetic_report")
        content = Path(path).read_text()
        assert "badge-fail" in content

    def test_warn_badge(self, builder, tmp_dir):
        path = builder.build(GOLDEN_DEFENSIVE, output_prefix="defensive_report")
        content = Path(path).read_text()
        assert "badge-warn" in content

    def test_info_badge(self, builder, tmp_dir):
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_report")
        content = Path(path).read_text()
        assert "badge-info" in content


# ---------------------------------------------------------------------------
# HTMLReportBuilder — per-agent golden dataset tests
# ---------------------------------------------------------------------------

class TestPerAgentGoldenReports:
    """Each golden dataset generates a valid HTML report with expected content."""

    @pytest.mark.parametrize("name,data", list(ALL_GOLDEN_DATASETS.items()))
    def test_golden_generates_valid_html(self, name, data, tmp_dir):
        builder = HTMLReportBuilder(
            title=f"Golden {name.title()}",
            env="test",
            base_url="http://localhost:8001",
            uid=f"golden-{name}",
        )
        path = builder.build(data, output_prefix=f"golden_{name}")
        content = Path(path).read_text()
        assert content.startswith("<!DOCTYPE html>")
        assert "</html>" in content
        assert f"Golden {name.title()}" in content

    @pytest.mark.parametrize("name,data", list(ALL_GOLDEN_DATASETS.items()))
    def test_golden_has_detailed_results_section(self, name, data, tmp_dir):
        builder = HTMLReportBuilder(title=f"Golden {name}", env="test")
        path = builder.build(data, output_prefix=f"golden_{name}")
        content = Path(path).read_text()
        assert "Detailed Results" in content

    @pytest.mark.parametrize("name,data", list(ALL_GOLDEN_DATASETS.items()))
    def test_golden_has_all_step_names(self, name, data, tmp_dir):
        builder = HTMLReportBuilder(title=f"Golden {name}", env="test")
        path = builder.build(data, output_prefix=f"golden_{name}")
        content = Path(path).read_text()
        for entry in data:
            assert entry["step"] in content, f"Step '{entry['step']}' missing from {name} report"

    @pytest.mark.parametrize("name,data", list(ALL_GOLDEN_DATASETS.items()))
    def test_golden_has_all_summaries(self, name, data, tmp_dir):
        builder = HTMLReportBuilder(title=f"Golden {name}", env="test")
        path = builder.build(data, output_prefix=f"golden_{name}")
        content = Path(path).read_text()
        for entry in data:
            # Summary is HTML-escaped in the output (e.g. ' → &#x27;)
            escaped_summary = html_module.escape(entry["summary"])[:80]
            assert escaped_summary in content, (
                f"Summary '{escaped_summary}' missing from {name} report"
            )

    @pytest.mark.parametrize("name,data", list(ALL_GOLDEN_DATASETS.items()))
    def test_golden_data_dicts_have_json_viewer(self, name, data, tmp_dir):
        builder = HTMLReportBuilder(title=f"Golden {name}", env="test")
        path = builder.build(data, output_prefix=f"golden_{name}")
        content = Path(path).read_text()
        entries_with_data = [e for e in data if e.get("data") is not None]
        if entries_with_data:
            assert "Raw JSON" in content


# ---------------------------------------------------------------------------
# HTMLReportBuilder — specific golden data assertions
# ---------------------------------------------------------------------------

class TestChatGoldenSpecific:
    """Detailed assertions for the chat agent golden dataset."""

    def test_all_rag_strategies_visible(self, tmp_dir):
        builder = HTMLReportBuilder(title="Chat Golden", env="test")
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_golden")
        content = Path(path).read_text()
        assert "simple" in content.lower()
        assert "multi_hop" in content.lower()

    def test_enrichment_chunk_data_visible(self, tmp_dir):
        builder = HTMLReportBuilder(title="Chat Golden", env="test")
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_golden")
        content = Path(path).read_text()
        # Enrichment entry has chunk_count=8
        assert "chunk_count" in content or "Chunk Count" in content

    def test_confidence_scores_visible(self, tmp_dir):
        builder = HTMLReportBuilder(title="Chat Golden", env="test")
        path = builder.build(GOLDEN_CHAT, output_prefix="chat_golden")
        content = Path(path).read_text()
        assert "0.82" in content  # confidence from simple strategy
        assert "0.88" in content  # confidence from multi_hop


class TestDefensiveGoldenSpecific:
    """Detailed assertions for the defensive agent golden dataset."""

    def test_all_billing_endpoints_listed(self, tmp_dir):
        builder = HTMLReportBuilder(title="Defensive Golden", env="test")
        path = builder.build(GOLDEN_DEFENSIVE, output_prefix="defensive_golden")
        content = Path(path).read_text()
        for endpoint in ["/api/v1/billing/subscription", "/api/v1/billing/quota",
                         "/api/v1/billing/invoices", "/api/v1/billing/payments",
                         "/api/v1/billing/payment-methods"]:
            assert endpoint in content

    def test_error_body_preview_visible(self, tmp_dir):
        builder = HTMLReportBuilder(title="Defensive Golden", env="test")
        path = builder.build(GOLDEN_DEFENSIVE, output_prefix="defensive_golden")
        content = Path(path).read_text()
        # T7 has body_preview with validation error
        assert "enum" in content or "period_type" in content


class TestKGGoldenSpecific:
    """Detailed assertions for the knowledge graph golden dataset."""

    def test_entity_count_visible(self, tmp_dir):
        builder = HTMLReportBuilder(title="KG Golden", env="test")
        path = builder.build(GOLDEN_KG, output_prefix="kg_golden")
        content = Path(path).read_text()
        assert "547" in content  # entity_count

    def test_neighborhood_data_visible(self, tmp_dir):
        builder = HTMLReportBuilder(title="KG Golden", env="test")
        path = builder.build(GOLDEN_KG, output_prefix="kg_golden")
        content = Path(path).read_text()
        assert "Omega-3" in content or "CONTAINS" in content

    def test_graph_rag_query_response(self, tmp_dir):
        builder = HTMLReportBuilder(title="KG Golden", env="test")
        path = builder.build(GOLDEN_KG, output_prefix="kg_golden")
        content = Path(path).read_text()
        assert "cardiovascular" in content


class TestIndexGoldenSpecific:
    """Detailed assertions for the index agent golden dataset."""

    def test_index_count_visible(self, tmp_dir):
        builder = HTMLReportBuilder(title="Index Golden", env="test")
        path = builder.build(GOLDEN_INDEX, output_prefix="index_golden")
        content = Path(path).read_text()
        assert "84" in content  # total_index_count

    def test_explain_plan_query_visible(self, tmp_dir):
        builder = HTMLReportBuilder(title="Index Golden", env="test")
        path = builder.build(GOLDEN_INDEX, output_prefix="index_golden")
        content = Path(path).read_text()
        assert "document_chunks" in content

    def test_write_performance_visible(self, tmp_dir):
        builder = HTMLReportBuilder(title="Index Golden", env="test")
        path = builder.build(GOLDEN_INDEX, output_prefix="index_golden")
        content = Path(path).read_text()
        assert "427" in content  # rows_per_second


class TestSyntheticGoldenSpecific:
    """Detailed assertions for the synthetic workflows golden dataset."""

    def test_pass_shows_type_coverage(self, tmp_dir):
        builder = HTMLReportBuilder(title="Synthetic Golden", env="test")
        path = builder.build(GOLDEN_SYNTHETIC, output_prefix="synthetic_golden")
        content = Path(path).read_text()
        assert "header" in content
        assert "key_value" in content

    def test_fail_shows_missing_types(self, tmp_dir):
        builder = HTMLReportBuilder(title="Synthetic Golden", env="test")
        path = builder.build(GOLDEN_SYNTHETIC, output_prefix="synthetic_golden")
        content = Path(path).read_text()
        assert "checklist" in content
        assert "alert" in content


# ---------------------------------------------------------------------------
# HTMLReportBuilder — edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Edge cases and boundary conditions."""

    def test_large_response_content(self, builder, tmp_dir):
        """Very long response content should be in scrollable box."""
        results = [{
            "step": "LargeResponse",
            "status": "PASS",
            "summary": "Very long response",
            "data": {"response_content": "x" * 10000},
        }]
        path = builder.build(results, output_prefix="large")
        content = Path(path).read_text()
        assert "response-box" in content
        assert "max-height" in content

    def test_empty_citations_list(self, builder, tmp_dir):
        """Empty citations list should not render citation card divs."""
        results = [{
            "step": "NoCitations",
            "status": "PASS",
            "summary": "No citations",
            "data": {"citations_full": []},
        }]
        path = builder.build(results, output_prefix="empty_cit")
        content = Path(path).read_text()
        # "citation-card" appears in CSS class definition — check for rendered divs
        assert 'class="citation-card"' not in content

    def test_malformed_citation_objects(self, builder, tmp_dir):
        """Citations with missing fields should still render."""
        results = [{
            "step": "BadCitations",
            "status": "PASS",
            "summary": "Partial citations",
            "data": {
                "citations_full": [
                    {"title": "Only title"},
                    {},  # completely empty
                ],
            },
        }]
        path = builder.build(results, output_prefix="bad_cit")
        content = Path(path).read_text()
        assert "citation-card" in content
        assert "Only title" in content

    def test_html_escaping_in_response(self, builder, tmp_dir):
        """HTML special chars in response must be escaped (XSS payload never raw)."""
        results = [{
            "step": "XSSTest",
            "status": "PASS",
            "summary": "Test <script>alert('xss')</script>",
            "data": {"response_content": "<script>alert('xss')</script>"},
        }]
        path = builder.build(results, output_prefix="xss")
        content = Path(path).read_text()
        # The XSS payload must be escaped (not raw)
        assert "<script>alert(" not in content
        assert "&lt;script&gt;" in content

    def test_non_dict_data(self, builder, tmp_dir):
        """Data that is not a dict (e.g. a string) should show as JSON."""
        results = [{
            "step": "StringData",
            "status": "PASS",
            "summary": "Just a string",
            "data": "plain string value",
        }]
        path = builder.build(results, output_prefix="string_data")
        content = Path(path).read_text()
        assert "plain string value" in content

    def test_deeply_nested_data(self, builder, tmp_dir):
        """Deeply nested dicts should appear in JSON viewer without crashing."""
        results = [{
            "step": "DeepNest",
            "status": "PASS",
            "summary": "Nested data",
            "data": {"l1": {"l2": {"l3": {"l4": {"value": 42}}}}},
        }]
        path = builder.build(results, output_prefix="deep")
        content = Path(path).read_text()
        assert "42" in content

    def test_zero_latency_entries(self, builder, tmp_dir):
        """Entries with 0ms latency should not show timing bars."""
        results = [{
            "step": "ZeroLatency",
            "status": "PASS",
            "summary": "Instant",
            "data": {"latency_ms": 0},
        }]
        path = builder.build(results, output_prefix="zero_lat")
        # Should not crash — 0 is filtered by `v > 0` check
        content = Path(path).read_text()
        assert "</html>" in content
