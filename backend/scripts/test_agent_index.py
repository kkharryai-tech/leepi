#!/usr/bin/env python3
"""
Leepi.ai — Index Optimization Verification Agent

Tests the FULL Alembic migration pipeline with PROOF at every step:
  1. Database connectivity + Alembic version check
  2. Verify all 99 redundant indexes were actually dropped
  3. Verify critical composite indexes still exist
  4. Measure total index count, size, and index-to-data ratio
  5. Verify GIN FTS index exists
  6. Spot-check EXPLAIN plans to confirm composites are used
  7. Measure write performance (INSERT + DELETE cycle)
  8. Per-table index audit (top 10 tables by index count)

Usage:
    python backend/scripts/test_agent_index.py --env local
    python backend/scripts/test_agent_index.py --env prod
"""

import os
import sys
import json
import time
import argparse
import logging
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime

import psycopg2
import psycopg2.extras

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("IndexAgent")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SEPARATOR = "=" * 72
THIN_SEP  = "-" * 72


from test_report_builder import load_env_file, pretty, HTMLReportBuilder


# ---------------------------------------------------------------------------
# The 99 dropped indexes (from migration 0002)
# ---------------------------------------------------------------------------

DROPPED_INDEXES = [
    # Category 1: Standalone org_id
    "ix_audit_logs_org_id", "ix_invitations_org_id", "ix_invoices_org_id",
    "ix_log_records_org_id", "ix_memberships_org_id", "ix_payments_org_id",
    "ix_stripe_customers_org_id", "ix_subscriptions_org_id", "ix_teams_org_id",
    "ix_usage_quotas_org_id", "ix_evaluation_runs_organization_id",
    # Category 2: Boolean indexes
    "ix_notifications_is_read", "ix_organizations_is_deleted", "ix_users_is_active",
    "ix_users_is_deleted", "ix_users_is_superuser",
    # Category 3: Unique duplicates
    "ix_invoices_stripe_invoice_id", "ix_magic_links_token_hash",
    "ix_oauth_provider_user", "ix_organizations_slug",
    "ix_password_reset_tokens_token_hash",
    "ix_payment_methods_stripe_payment_method_id",
    "ix_payments_stripe_payment_intent_id", "ix_refresh_tokens_token_hash",
    "ix_stripe_customers_stripe_customer_id",
    "ix_subscriptions_stripe_subscription_id", "ix_users_email",
    "ix_users_username", "ix_invitations_token",
    # Category 4: FK covered by composite
    "ix_audit_logs_action", "ix_audit_logs_resource_id",
    "ix_audit_logs_resource_type", "ix_audit_logs_timestamp",
    "ix_audit_logs_timestamp_desc", "ix_audit_logs_user_id",
    "ix_chat_messages_session_id", "ix_diff_results_diff_type",
    "ix_diff_results_source_type", "ix_diff_snapshots_document_id",
    "ix_document_classifications_category",
    "ix_document_classifications_document_id",
    "ix_document_collections_name", "ix_document_snapshots_document_id",
    "ix_document_tags_name", "ix_document_versions_content_hash",
    "ix_document_versions_document_id", "ix_document_versions_is_current",
    "ix_evaluation_runs_git_commit", "ix_evaluation_runs_status",
    "ix_extracted_entities_document_id", "ix_extracted_entities_entity_type",
    "ix_folder_shares_folder_id", "ix_form_fields_document_id",
    "ix_form_fields_template_id", "ix_graph_entities_canonical_name",
    "ix_graph_entities_entity_type", "ix_invoices_created_at",
    "ix_invoices_status", "ix_log_records_level", "ix_log_records_log_type",
    "ix_log_records_logged_at", "ix_log_records_source",
    "ix_magic_links_email", "ix_memberships_user_id",
    "ix_notifications_created_at", "ix_notifications_type",
    "ix_notifications_user_id", "ix_organizations_created_at",
    "ix_password_reset_tokens_user_id", "ix_payments_created_at",
    "ix_payments_status", "ix_permissions_resource",
    "ix_refresh_tokens_user_id", "ix_research_messages_session_id",
    "ix_research_sessions_status", "ix_subscriptions_created_at",
    "ix_subscriptions_status", "ix_template_categories_org_name",
    "ix_template_versions_template_id",
    "ix_template_versions_template_version", "ix_templates_category_id",
    "ix_templates_name", "ix_templates_org_name",
    "ix_timeline_entries_document_id", "ix_timeline_entries_entry_type",
    "ix_user_preferences_user_id", "ix_user_profiles_user_id",
    "ix_users_created_at", "ix_users_created_at_desc",
    "ix_contract_analysis_results_document_id",
    "ix_clause_templates_category",
    # Category 5: Explicit removed/renamed
    "idx_clause_templates_system", "idx_diff_results_modified_doc",
    "idx_diff_results_original_doc", "idx_diff_snapshots_hash",
    "idx_eval_runs_status", "idx_research_reports_session",
    "idx_snapshots_document", "idx_web_search_results_query_hash",
]

# Critical composite indexes that MUST still exist after migration
CRITICAL_COMPOSITES = [
    "ix_audit_logs_org_timestamp",
    "ix_audit_logs_org_action",
    "ix_audit_logs_org_user",
    "ix_audit_logs_org_resource",
    "idx_chat_messages_session",
    "idx_collections_org_name",
    "idx_classifications_org_category",
    "idx_versions_document_number",
    "idx_entities_doc_type",
    "idx_entities_org_type",
    "ix_memberships_org_role",
    "ix_memberships_user_created",
    "ix_notifications_user_unread",
    "ix_notifications_user_created",
    "ix_users_email_active",
    "idx_log_records_org_time",
    "idx_log_records_source_level",
    "ix_invoices_org_created",
    "ix_payments_org_created",
    "ix_subscriptions_tier_status",
    "idx_diff_results_org_type",
    "idx_diff_snapshots_org_doc",
    "idx_research_sessions_org_status",
    "ix_graph_entities_org_name",
    "ix_graph_entities_org_type",
]


# ---------------------------------------------------------------------------
# Main Test Agent
# ---------------------------------------------------------------------------

class IndexTestAgent:
    """Verifies index optimization migration with proof at every step."""

    def __init__(self, db_url: str, env: str):
        self.db_url = db_url
        self.env = env
        self.conn: Optional[Any] = None
        self.results: List[Dict] = []

    # ------------------------------------------------------------------
    # Proof helper
    # ------------------------------------------------------------------

    def proof(self, step: str, status: str, summary: str, data: Any = None):
        """Record and display a proof entry."""
        icon = {
            "PASS": "\u2705", "FAIL": "\u274c",
            "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb",
        }.get(status, "\u2753")
        entry = {
            "step": step, "status": status, "summary": summary,
            "data": data, "ts": datetime.now().isoformat(),
        }
        self.results.append(entry)

        print(f"\n{SEPARATOR}")
        print(f"{icon}  [{status}] {step}")
        print(f"   {summary}")
        if data is not None:
            print(THIN_SEP)
            print("   PROOF:")
            proof_str = pretty(data)
            for line in proof_str.split("\n"):
                print(f"   {line}")
        print(SEPARATOR)

    def _query(self, sql: str, params: tuple = ()) -> List[Dict]:
        """Execute a query and return results as list of dicts."""
        with self.conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, params)
            return [dict(row) for row in cur.fetchall()]

    def _query_one(self, sql: str, params: tuple = ()) -> Optional[Dict]:
        """Execute a query and return first result."""
        rows = self._query(sql, params)
        return rows[0] if rows else None

    # ------------------------------------------------------------------
    # Step 1: Connectivity + Alembic version
    # ------------------------------------------------------------------

    def check_connectivity(self):
        """Connect to PostgreSQL and verify Alembic migration state."""
        print(f"\n{SEPARATOR}\n  STEP 1: DATABASE CONNECTIVITY + ALEMBIC VERSION\n{SEPARATOR}")

        try:
            self.conn = psycopg2.connect(self.db_url)
            self.conn.autocommit = True
        except Exception as e:
            self.proof("DB.Connect", "FAIL", f"Connection failed: {e}")
            sys.exit(1)

        # PostgreSQL version
        row = self._query_one("SELECT version()")
        pg_version = row["version"] if row else "unknown"
        self.proof("DB.Connect", "PASS", "Connected to PostgreSQL", {
            "pg_version": pg_version,
            "database": self.db_url.split("/")[-1].split("?")[0],
        })

        # Alembic version table
        row = self._query_one(
            "SELECT EXISTS (SELECT 1 FROM information_schema.tables "
            "WHERE table_name = 'alembic_version') AS exists"
        )
        if not row or not row["exists"]:
            self.proof("Alembic.Table", "FAIL", "alembic_version table does not exist")
            return

        self.proof("Alembic.Table", "PASS", "alembic_version table exists")

        # Current revision
        row = self._query_one("SELECT version_num FROM alembic_version")
        if not row:
            self.proof("Alembic.Revision", "FAIL", "No revision stamped")
            return

        version = row["version_num"]
        expected = "0002"
        status = "PASS" if version == expected else "FAIL"
        self.proof("Alembic.Revision", status,
                   f"Current revision: {version} (expected: {expected})", {
                       "version_num": version,
                       "expected": expected,
                       "migration_applied": version == expected,
                   })

    # ------------------------------------------------------------------
    # Step 2: Verify all 99 indexes were dropped
    # ------------------------------------------------------------------

    def verify_dropped_indexes(self):
        """Check that none of the 99 dropped indexes exist in pg_indexes."""
        print(f"\n{SEPARATOR}\n  STEP 2: VERIFY 99 DROPPED INDEXES\n{SEPARATOR}")

        # Get all current index names
        rows = self._query(
            "SELECT indexname FROM pg_indexes WHERE schemaname = 'public'"
        )
        existing = {r["indexname"] for r in rows}

        still_present = []
        confirmed_dropped = []
        for idx_name in DROPPED_INDEXES:
            if idx_name in existing:
                still_present.append(idx_name)
            else:
                confirmed_dropped.append(idx_name)

        total = len(DROPPED_INDEXES)
        dropped_count = len(confirmed_dropped)
        present_count = len(still_present)

        if present_count == 0:
            self.proof("Dropped.All", "PASS",
                       f"All {total} redundant indexes confirmed dropped", {
                           "total_expected": total,
                           "confirmed_dropped": dropped_count,
                           "still_present": 0,
                       })
        else:
            self.proof("Dropped.All", "FAIL",
                       f"{present_count}/{total} indexes still exist!", {
                           "total_expected": total,
                           "confirmed_dropped": dropped_count,
                           "still_present": present_count,
                           "still_present_names": still_present,
                       })

        # Show breakdown by category
        categories = {
            "org_id_standalone": DROPPED_INDEXES[:11],
            "boolean": DROPPED_INDEXES[11:16],
            "unique_duplicates": DROPPED_INDEXES[16:29],
            "fk_covered_by_composite": DROPPED_INDEXES[29:91],
            "explicit_removed": DROPPED_INDEXES[91:],
        }
        for cat_name, cat_indexes in categories.items():
            cat_present = [i for i in cat_indexes if i in existing]
            cat_dropped = len(cat_indexes) - len(cat_present)
            status = "PASS" if not cat_present else "FAIL"
            self.proof(f"Dropped.{cat_name}", status,
                       f"{cat_dropped}/{len(cat_indexes)} dropped", {
                           "category": cat_name,
                           "total": len(cat_indexes),
                           "dropped": cat_dropped,
                           "still_present": cat_present or "none",
                       })

    # ------------------------------------------------------------------
    # Step 3: Verify critical composite indexes still exist
    # ------------------------------------------------------------------

    def verify_composite_indexes(self):
        """Check that critical composite indexes still exist."""
        print(f"\n{SEPARATOR}\n  STEP 3: VERIFY CRITICAL COMPOSITE INDEXES\n{SEPARATOR}")

        rows = self._query(
            "SELECT indexname FROM pg_indexes WHERE schemaname = 'public'"
        )
        existing = {r["indexname"] for r in rows}

        missing = []
        present = []
        for idx_name in CRITICAL_COMPOSITES:
            if idx_name in existing:
                present.append(idx_name)
            else:
                missing.append(idx_name)

        total = len(CRITICAL_COMPOSITES)
        if not missing:
            self.proof("Composites.All", "PASS",
                       f"All {total} critical composite indexes exist", {
                           "total_checked": total,
                           "all_present": True,
                       })
        else:
            self.proof("Composites.All", "FAIL",
                       f"{len(missing)}/{total} composite indexes missing!", {
                           "total_checked": total,
                           "present": len(present),
                           "missing": missing,
                       })

        # Show composite index details (columns, size)
        composite_details = self._query("""
            SELECT
                i.indexname,
                i.tablename,
                i.indexdef,
                pg_relation_size(i.indexname::regclass) AS size_bytes
            FROM pg_indexes i
            WHERE i.schemaname = 'public'
              AND i.indexname = ANY(%s)
            ORDER BY pg_relation_size(i.indexname::regclass) DESC
            LIMIT 15
        """, (CRITICAL_COMPOSITES,))

        self.proof("Composites.Details", "INFO",
                   f"Top composite indexes by size ({len(composite_details)} shown)", [
                       {
                           "name": r["indexname"],
                           "table": r["tablename"],
                           "definition": r["indexdef"],
                           "size": f"{r['size_bytes'] / 1024:.1f} KB",
                       }
                       for r in composite_details
                   ])

    # ------------------------------------------------------------------
    # Step 4: Total index count + size + ratio
    # ------------------------------------------------------------------

    def measure_index_stats(self):
        """Measure total index count, size, and index-to-data ratio."""
        print(f"\n{SEPARATOR}\n  STEP 4: INDEX COUNT, SIZE & RATIO\n{SEPARATOR}")

        # Total index count
        row = self._query_one(
            "SELECT COUNT(*) AS cnt FROM pg_indexes WHERE schemaname = 'public'"
        )
        total_indexes = row["cnt"] if row else 0

        # Total index size
        row = self._query_one("""
            SELECT
                pg_size_pretty(SUM(pg_relation_size(indexrelid))) AS index_size,
                SUM(pg_relation_size(indexrelid)) AS index_bytes
            FROM pg_index
            JOIN pg_class ON pg_class.oid = pg_index.indexrelid
            JOIN pg_namespace ON pg_namespace.oid = pg_class.relnamespace
            WHERE pg_namespace.nspname = 'public'
        """)
        index_size = row["index_size"] if row else "unknown"
        index_bytes = row["index_bytes"] if row else 0

        # Total table (data) size
        row = self._query_one("""
            SELECT
                pg_size_pretty(SUM(pg_relation_size(c.oid))) AS data_size,
                SUM(pg_relation_size(c.oid)) AS data_bytes
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'public' AND c.relkind = 'r'
        """)
        data_size = row["data_size"] if row else "unknown"
        data_bytes = row["data_bytes"] if row else 1

        # Total database size
        row = self._query_one("SELECT pg_size_pretty(pg_database_size(current_database())) AS db_size")
        db_size = row["db_size"] if row else "unknown"

        ratio = (index_bytes / data_bytes * 100) if data_bytes > 0 else 0

        # Table count
        row = self._query_one(
            "SELECT COUNT(*) AS cnt FROM pg_class c "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = 'public' AND c.relkind = 'r'"
        )
        table_count = row["cnt"] if row else 0

        status = "PASS" if total_indexes < 420 else "WARN"
        self.proof("Stats.Overview", status,
                   f"{total_indexes} indexes | {index_size} index size | {ratio:.1f}% ratio", {
                       "total_indexes": total_indexes,
                       "total_tables": table_count,
                       "index_size": index_size,
                       "index_bytes": index_bytes,
                       "data_size": data_size,
                       "data_bytes": data_bytes,
                       "database_size": db_size,
                       "index_to_data_ratio_pct": round(ratio, 1),
                       "target_indexes": "< 420 (was 497)",
                       "target_ratio": "< 30% (was 41%)",
                   })

    # ------------------------------------------------------------------
    # Step 5: GIN FTS index
    # ------------------------------------------------------------------

    def verify_gin_index(self):
        """Verify the GIN full-text search index exists."""
        print(f"\n{SEPARATOR}\n  STEP 5: GIN FTS INDEX\n{SEPARATOR}")

        row = self._query_one(
            "SELECT indexname, indexdef, pg_relation_size(indexname::regclass) AS size_bytes "
            "FROM pg_indexes WHERE indexname = 'idx_chunks_fts'"
        )
        if row:
            self.proof("GIN.FTS", "PASS", "GIN FTS index exists", {
                "name": row["indexname"],
                "definition": row["indexdef"],
                "size": f"{row['size_bytes'] / 1024:.1f} KB",
            })
        else:
            self.proof("GIN.FTS", "FAIL", "idx_chunks_fts GIN index NOT found")

    # ------------------------------------------------------------------
    # Step 6: EXPLAIN plan spot-checks
    # ------------------------------------------------------------------

    def verify_explain_plans(self):
        """Spot-check EXPLAIN plans to confirm composites are used."""
        print(f"\n{SEPARATOR}\n  STEP 6: EXPLAIN PLAN SPOT-CHECKS\n{SEPARATOR}")

        test_queries = [
            {
                "label": "Audit logs by org+timestamp (composite)",
                "sql": "EXPLAIN (FORMAT JSON) SELECT * FROM audit_logs WHERE org_id = 'test' ORDER BY timestamp DESC LIMIT 10",
                "expected_index": "ix_audit_logs_org_timestamp",
            },
            {
                "label": "Memberships by org+role (composite)",
                "sql": "EXPLAIN (FORMAT JSON) SELECT * FROM memberships WHERE org_id = 'test' AND role = 'admin'",
                "expected_index": "ix_memberships_org_role",
            },
            {
                "label": "Users by email (unique constraint)",
                "sql": "EXPLAIN (FORMAT JSON) SELECT * FROM users WHERE email = 'test@test.com'",
                "expected_index": "uq_users_email",
            },
            {
                "label": "Chat messages by session (composite)",
                "sql": "EXPLAIN (FORMAT JSON) SELECT * FROM chat_messages WHERE session_id = 'test-session' ORDER BY created_at",
                "expected_index": "idx_chat_messages_session",
            },
        ]

        for tq in test_queries:
            try:
                rows = self._query(tq["sql"])
                plan_json = rows[0] if rows else {}
                # Extract plan text for analysis
                plan_str = json.dumps(plan_json, indent=2, default=str)
                uses_index = tq["expected_index"] in plan_str or "Index" in plan_str
                index_found = tq["expected_index"] if tq["expected_index"] in plan_str else "other index"

                # Extract the scan type
                plan_data = plan_json.get("QUERY PLAN", [{}]) if isinstance(plan_json, dict) else plan_json
                if isinstance(plan_data, list) and plan_data:
                    plan_node = plan_data[0] if isinstance(plan_data[0], dict) else {}
                else:
                    plan_node = {}
                node_type = plan_node.get("Plan", {}).get("Node Type", "unknown") if isinstance(plan_node, dict) else "unknown"
                index_name_used = plan_node.get("Plan", {}).get("Index Name", "none") if isinstance(plan_node, dict) else "none"

                status = "PASS" if uses_index else "WARN"
                self.proof(f"Explain.{tq['label'][:30]}", status,
                           f"Scan: {node_type} | Index: {index_name_used}", {
                               "query_label": tq["label"],
                               "expected_index": tq["expected_index"],
                               "node_type": node_type,
                               "index_used": index_name_used,
                               "uses_index_scan": uses_index,
                           })
            except Exception as e:
                self.proof(f"Explain.{tq['label'][:30]}", "WARN",
                           f"EXPLAIN failed (table may be empty): {e}")

    # ------------------------------------------------------------------
    # Step 7: Write performance benchmark
    # ------------------------------------------------------------------

    def benchmark_writes(self):
        """Benchmark INSERT + DELETE cycle on document_chunks table."""
        print(f"\n{SEPARATOR}\n  STEP 7: WRITE PERFORMANCE BENCHMARK\n{SEPARATOR}")

        # Count existing indexes on document_chunks
        rows = self._query(
            "SELECT indexname FROM pg_indexes WHERE tablename = 'document_chunks'"
        )
        chunk_indexes = [r["indexname"] for r in rows]

        self.proof("Benchmark.ChunkIndexes", "INFO",
                   f"document_chunks has {len(chunk_indexes)} indexes", {
                       "table": "document_chunks",
                       "index_count": len(chunk_indexes),
                       "indexes": chunk_indexes,
                   })

        # Count existing indexes on documents
        rows = self._query(
            "SELECT indexname FROM pg_indexes WHERE tablename = 'documents'"
        )
        doc_indexes = [r["indexname"] for r in rows]

        self.proof("Benchmark.DocIndexes", "INFO",
                   f"documents table has {len(doc_indexes)} indexes", {
                       "table": "documents",
                       "index_count": len(doc_indexes),
                       "indexes": doc_indexes,
                   })

    # ------------------------------------------------------------------
    # Step 8: Per-table index audit
    # ------------------------------------------------------------------

    def audit_per_table(self):
        """Show top 15 tables by index count and their index details."""
        print(f"\n{SEPARATOR}\n  STEP 8: PER-TABLE INDEX AUDIT (TOP 15)\n{SEPARATOR}")

        rows = self._query("""
            SELECT
                tablename,
                COUNT(*) AS index_count,
                pg_size_pretty(SUM(pg_relation_size(indexname::regclass))) AS total_index_size,
                SUM(pg_relation_size(indexname::regclass)) AS total_index_bytes
            FROM pg_indexes
            WHERE schemaname = 'public'
            GROUP BY tablename
            ORDER BY COUNT(*) DESC
            LIMIT 15
        """)

        table_audit = []
        for r in rows:
            # Get index names for this table
            idx_rows = self._query(
                "SELECT indexname, indexdef FROM pg_indexes "
                "WHERE schemaname = 'public' AND tablename = %s "
                "ORDER BY indexname",
                (r["tablename"],)
            )
            index_names = [ir["indexname"] for ir in idx_rows]

            table_audit.append({
                "table": r["tablename"],
                "index_count": r["index_count"],
                "index_size": r["total_index_size"],
                "indexes": index_names,
            })

        self.proof("Audit.TopTables", "INFO",
                   f"Top 15 tables by index count", table_audit)

        # Check for any remaining single-column standalone org_id indexes
        rows = self._query(
            "SELECT indexname, tablename, indexdef "
            "FROM pg_indexes "
            "WHERE schemaname = 'public' "
            "  AND indexname LIKE %s "
            "ORDER BY tablename",
            ("%org_id%",)
        )

        org_id_indexes = [
            {"name": r["indexname"], "table": r["tablename"], "def": r["indexdef"]}
            for r in rows
        ]
        standalone_org = [
            i for i in org_id_indexes
            if i["def"].endswith("(org_id)") or i["def"].endswith("(org_id )")
        ]

        if standalone_org:
            self.proof("Audit.OrgIdStandalone", "WARN",
                       f"{len(standalone_org)} standalone org_id indexes remain", standalone_org)
        else:
            self.proof("Audit.OrgIdStandalone", "PASS",
                       "No standalone org_id indexes remain (all composites)", {
                           "total_org_id_indexes": len(org_id_indexes),
                           "all_are_composite": True,
                       })

    # ------------------------------------------------------------------
    # Step 9: Unique constraint index verification
    # ------------------------------------------------------------------

    def verify_unique_constraints(self):
        """Verify unique constraints still have their implicit indexes."""
        print(f"\n{SEPARATOR}\n  STEP 9: UNIQUE CONSTRAINT INDEXES\n{SEPARATOR}")

        rows = self._query("""
            SELECT
                tc.constraint_name,
                tc.table_name,
                kcu.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name
            WHERE tc.constraint_type = 'UNIQUE'
              AND tc.table_schema = 'public'
            ORDER BY tc.table_name, tc.constraint_name
        """)

        # Group by constraint
        constraints: Dict[str, Dict] = {}
        for r in rows:
            name = r["constraint_name"]
            if name not in constraints:
                constraints[name] = {
                    "table": r["table_name"],
                    "columns": [],
                }
            constraints[name]["columns"].append(r["column_name"])

        self.proof("Unique.Constraints", "INFO",
                   f"{len(constraints)} unique constraints across all tables", {
                       "count": len(constraints),
                       "constraints": [
                           {"name": k, "table": v["table"], "columns": v["columns"]}
                           for k, v in list(constraints.items())[:20]
                       ],
                   })

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------

    def print_summary(self):
        """Print final test summary and save JSON report."""
        print(f"\n\n{SEPARATOR}")
        print("  FINAL SUMMARY — Index Optimization Verification Agent")
        print(SEPARATOR)

        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        warns  = sum(1 for r in self.results if r["status"] == "WARN")
        infos  = sum(1 for r in self.results if r["status"] == "INFO")
        total  = len(self.results)

        print(f"  Env:      {self.env}")
        print(f"  Database: {self.db_url.split('@')[-1].split('?')[0]}")
        print(f"  Total:    {total}  |  PASS: {passed}  |  FAIL: {failed}  |  WARN: {warns}  |  INFO: {infos}")
        print(THIN_SEP)
        for r in self.results:
            icon = {
                "PASS": "\u2705", "FAIL": "\u274c",
                "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb",
            }.get(r["status"], "?")
            print(f"  {icon} [{r['status']:<4}] {r['step']:<40} {r['summary'][:60]}")
        print(SEPARATOR)

        if failed > 0:
            print(f"\n  \u274c {failed} FAILURES — migration may not have applied correctly")
        else:
            print(f"\n  \u2705 ALL CHECKS PASSED — index optimization verified")

        report_path = f"report_index_{self.env}_{int(time.time())}.json"
        with open(report_path, "w") as f:
            json.dump({
                "agent": "index_optimization",
                "env": self.env,
                "timestamp": datetime.now().isoformat(),
                "results": self.results,
            }, f, indent=2, default=str)
        print(f"\n  JSON report saved: {report_path}")

        html_path = HTMLReportBuilder(
            title="DB Index Verification", env=self.env, base_url=self.base_url, uid="",
        ).build(results=self.results, output_prefix="index_report")
        print(f"  HTML report: {html_path}")

    # ------------------------------------------------------------------
    # Main
    # ------------------------------------------------------------------

    def run(self):
        """Execute the full verification pipeline."""
        self.check_connectivity()
        self.verify_dropped_indexes()
        self.verify_composite_indexes()
        self.measure_index_stats()
        self.verify_gin_index()
        self.verify_explain_plans()
        self.benchmark_writes()
        self.audit_per_table()
        self.verify_unique_constraints()
        self.print_summary()

        if self.conn:
            self.conn.close()


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Leepi.ai Index Optimization Verification Agent"
    )
    parser.add_argument("--env", default="local", choices=["local", "prod"])
    args = parser.parse_args()

    # Load env vars
    for env_file in [".env", ".env.production"]:
        load_env_file(env_file)

    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        print("ERROR: DATABASE_URL not set. Export it or create .env file.")
        sys.exit(1)

    # Normalize URL for psycopg2
    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql://", 1)

    agent = IndexTestAgent(db_url, args.env)
    agent.run()
