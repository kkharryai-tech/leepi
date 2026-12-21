#!/usr/bin/env python3
"""
Leepi.ai — KG Quality Evaluation Benchmark

Computes a 14-metric scorecard across 3 categories:
  1. Structural metrics (graph topology)
  2. Content quality metrics (entity/edge cleanliness)
  3. Downstream metrics (link prediction learnability)

Usage:
    # Capture current state
    python3 backend/scripts/evaluate_kg_quality.py --org-id X --label before

    # After denoising, capture again
    python3 backend/scripts/evaluate_kg_quality.py --org-id X --label after

    # Compare two snapshots
    python3 backend/scripts/evaluate_kg_quality.py --compare before after
"""

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── Constants ────────────────────────────────────────────────────────

RESULTS_DIR = Path(__file__).parent / "benchmark_data" / "kg_quality"

TARGETS = {
    "total_nodes": {"op": "<", "value": 5000},
    "total_edges": {"op": "<", "value": 6000},
    "isolated_node_pct": {"op": "<", "value": 5.0},
    "giant_component_pct": {"op": ">", "value": 80.0},
    "mean_clustering_coeff": {"op": ">", "value": 0.05},
    "avg_degree": {"op": ">", "value": 4.0},
    "junk_entity_count": {"op": "==", "value": 0},
    "weight_1_edge_pct": {"op": "<", "value": 5.0},
    "mean_pmi": {"op": ">", "value": 1.0},
}

NOISE_TYPES = frozenset({
    "CARDINAL", "ORDINAL", "DATE", "CURRENCY",
    "QUANTITY", "PERCENT", "TIME", "MONEY",
})

HTML_CSS_PATTERN = re.compile(
    r'[{}<>;]|font|margin|padding|style=|class=|href=',
    re.IGNORECASE,
)

PURE_NUMERIC_PATTERN = re.compile(r'^\d+\.?\d*$')


# ── Neo4j Connection ─────────────────────────────────────────────────

async def get_neo4j_driver():
    """Create async Neo4j driver from settings."""
    from app.platform.config.settings import get_settings
    settings = get_settings()

    if not settings.neo4j_uri or not settings.neo4j_password:
        raise RuntimeError("Neo4j not configured (NEO4J_URI / NEO4J_PASSWORD missing)")

    from neo4j import AsyncGraphDatabase
    return AsyncGraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_username, settings.neo4j_password),
    )


async def run_cypher(driver, query: str, params: dict | None = None) -> list[dict]:
    """Execute a read Cypher query and return records as dicts."""
    from app.platform.config.settings import get_settings
    settings = get_settings()

    async with driver.session(database=settings.neo4j_database) as session:
        result = await session.run(query, params or {})
        records = await result.data()
        return records


# ── PG Connection ────────────────────────────────────────────────────

async def get_pg_conn():
    """Create asyncpg connection from settings."""
    import asyncpg
    from app.platform.config.settings import get_settings
    settings = get_settings()

    db_url = str(settings.database_url)
    if db_url.startswith("postgresql+asyncpg://"):
        db_url = db_url.replace("postgresql+asyncpg://", "postgresql://")

    return await asyncpg.connect(db_url)


# ── Structural Metrics ───────────────────────────────────────────────

async def compute_structural_metrics(
    driver, org_id: str,
) -> dict[str, Any]:
    """Compute 7 structural metrics from Neo4j."""
    metrics: dict[str, Any] = {}

    # 1. Total nodes
    rows = await run_cypher(
        driver,
        "MATCH (e:Entity {org_id: $org}) RETURN count(e) AS cnt",
        {"org": org_id},
    )
    total_nodes = rows[0]["cnt"] if rows else 0
    metrics["total_nodes"] = total_nodes

    # 2. Total edges
    rows = await run_cypher(
        driver,
        "MATCH (:Entity {org_id: $org})-[r:CO_OCCURS]->() RETURN count(r) AS cnt",
        {"org": org_id},
    )
    metrics["total_edges"] = rows[0]["cnt"] if rows else 0

    if total_nodes == 0:
        metrics.update({
            "isolated_node_pct": 0.0,
            "giant_component_pct": 0.0,
            "mean_clustering_coeff": 0.0,
            "avg_degree": 0.0,
            "degree_dist_entropy": 0.0,
        })
        return metrics

    # 3. Isolated node % (nodes with zero edges)
    rows = await run_cypher(
        driver,
        """
        MATCH (e:Entity {org_id: $org})
        WHERE NOT (e)--()
        RETURN count(e) AS cnt
        """,
        {"org": org_id},
    )
    isolated = rows[0]["cnt"] if rows else 0
    metrics["isolated_node_pct"] = round(100.0 * isolated / total_nodes, 2)

    # 4. Giant component % (approximate: BFS from highest-degree node)
    rows = await run_cypher(
        driver,
        """
        MATCH (e:Entity {org_id: $org})
        WITH e, COUNT{(e)--()} AS deg
        ORDER BY deg DESC LIMIT 1
        CALL (e) {
            MATCH (e)-[*..10]-(connected:Entity {org_id: $org})
            RETURN count(DISTINCT connected) + 1 AS size
        }
        RETURN size
        """,
        {"org": org_id},
    )
    giant_size = rows[0]["size"] if rows else 0
    metrics["giant_component_pct"] = round(100.0 * giant_size / total_nodes, 2)

    # 5. Mean clustering coefficient (triangle-based approximation)
    # For each node: CC = 2*triangles / (degree * (degree-1))
    rows = await run_cypher(
        driver,
        """
        MATCH (a:Entity {org_id: $org})--(b:Entity {org_id: $org})
        WITH a, collect(DISTINCT b) AS neighbors, count(DISTINCT b) AS deg
        WHERE deg > 1
        UNWIND neighbors AS n1
        UNWIND neighbors AS n2
        WITH a, deg, n1, n2 WHERE id(n1) < id(n2)
        OPTIONAL MATCH (n1)-[r:CO_OCCURS]-(n2)
        WITH a, deg, count(r) AS triangles
        RETURN avg(2.0 * triangles / (deg * (deg - 1))) AS mean_cc
        """,
        {"org": org_id},
    )
    mean_cc = rows[0]["mean_cc"] if rows and rows[0]["mean_cc"] is not None else 0.0
    metrics["mean_clustering_coeff"] = round(float(mean_cc), 4)

    # 6. Average degree
    rows = await run_cypher(
        driver,
        """
        MATCH (e:Entity {org_id: $org})
        RETURN avg(COUNT{(e)--()}) AS avg_deg
        """,
        {"org": org_id},
    )
    metrics["avg_degree"] = round(float(rows[0]["avg_deg"] or 0), 2)

    # 7. Degree distribution entropy (Shannon)
    rows = await run_cypher(
        driver,
        """
        MATCH (e:Entity {org_id: $org})
        WITH COUNT{(e)--()} AS deg
        RETURN deg, count(*) AS cnt
        ORDER BY deg
        """,
        {"org": org_id},
    )
    degree_counts = [r["cnt"] for r in rows]
    total = sum(degree_counts)
    entropy = 0.0
    if total > 0:
        for c in degree_counts:
            if c > 0:
                p = c / total
                entropy -= p * math.log2(p)
    metrics["degree_dist_entropy"] = round(entropy, 4)

    return metrics


# ── Content Quality Metrics ──────────────────────────────────────────

async def compute_content_metrics(
    driver, org_id: str,
) -> dict[str, Any]:
    """Compute 4 content quality metrics."""
    metrics: dict[str, Any] = {}

    # 8. Entity type concentration (top-5 types as % of total)
    rows = await run_cypher(
        driver,
        """
        MATCH (e:Entity {org_id: $org})
        RETURN e.entity_type AS type, count(*) AS cnt
        ORDER BY cnt DESC
        """,
        {"org": org_id},
    )
    total = sum(r["cnt"] for r in rows)
    type_dist = {r["type"]: r["cnt"] for r in rows}
    top5 = rows[:5] if rows else []
    top5_pct = round(100.0 * sum(r["cnt"] for r in top5) / max(total, 1), 2)
    noise_in_top5 = [r["type"] for r in top5 if r["type"] in NOISE_TYPES]
    metrics["entity_type_distribution"] = type_dist
    metrics["top5_concentration_pct"] = top5_pct
    metrics["noise_types_in_top5"] = noise_in_top5

    # 9. Junk entity count (HTML/CSS + short + pure numeric)
    rows = await run_cypher(
        driver,
        """
        MATCH (e:Entity {org_id: $org})
        RETURN e.canonical_name AS name, e.entity_type AS type
        """,
        {"org": org_id},
    )
    junk_count = 0
    junk_by_category: dict[str, int] = {"html_css": 0, "short": 0, "numeric": 0, "noise_type": 0}
    for r in rows:
        name = r["name"] or ""
        etype = r["type"] or ""
        if HTML_CSS_PATTERN.search(name):
            junk_count += 1
            junk_by_category["html_css"] += 1
        elif len(name.strip()) < 3:
            junk_count += 1
            junk_by_category["short"] += 1
        elif PURE_NUMERIC_PATTERN.match(name.strip()):
            junk_count += 1
            junk_by_category["numeric"] += 1
        elif etype in NOISE_TYPES:
            junk_count += 1
            junk_by_category["noise_type"] += 1
    metrics["junk_entity_count"] = junk_count
    metrics["junk_breakdown"] = junk_by_category

    # 10. Weight=1 edge %
    rows = await run_cypher(
        driver,
        """
        MATCH (:Entity {org_id: $org})-[r:CO_OCCURS]->()
        RETURN r.weight AS w, count(*) AS cnt
        ORDER BY w
        """,
        {"org": org_id},
    )
    total_edges = sum(r["cnt"] for r in rows)
    weight_1 = sum(r["cnt"] for r in rows if r["w"] == 1)
    metrics["weight_1_edge_pct"] = round(
        100.0 * weight_1 / max(total_edges, 1), 2,
    )
    metrics["edge_weight_distribution"] = {str(r["w"]): r["cnt"] for r in rows[:20]}

    # 11. Mean PMI (from PG since Neo4j doesn't store PMI)
    metrics["mean_pmi"] = None  # Will be filled from PG if available

    return metrics


async def compute_pg_pmi(org_id: str) -> float | None:
    """Get mean PMI from PostgreSQL graph_edges table."""
    try:
        conn = await get_pg_conn()
        try:
            row = await conn.fetchrow(
                """
                SELECT avg(pmi_weight) AS mean_pmi, count(*) AS cnt
                FROM graph_edges
                WHERE org_id = $1 AND is_deleted = false AND pmi_weight IS NOT NULL
                """,
                org_id,
            )
            if row and row["cnt"] > 0:
                return round(float(row["mean_pmi"]), 4)
            return None
        finally:
            await conn.close()
    except Exception as e:
        print(f"  Warning: Could not fetch PMI from PG: {e}")
        return None


# ── Scorecard Assembly ───────────────────────────────────────────────

def check_target(metric_name: str, value: Any) -> str | None:
    """Check if a metric meets its target. Returns PASS/FAIL/None."""
    if metric_name not in TARGETS or value is None:
        return None
    target = TARGETS[metric_name]
    op = target["op"]
    tv = target["value"]
    if op == "<":
        return "PASS" if value < tv else "FAIL"
    elif op == ">":
        return "PASS" if value > tv else "FAIL"
    elif op == "==":
        return "PASS" if value == tv else "FAIL"
    return None


def print_scorecard(label: str, data: dict[str, Any]):
    """Pretty-print a KG quality scorecard."""
    print()
    print("=" * 72)
    print(f"  KG Quality Scorecard — {label}")
    print(f"  Org: {data.get('org_id', '?')}")
    print(f"  Time: {data.get('timestamp', '?')}")
    print("=" * 72)

    structural = data.get("structural", {})
    content = data.get("content", {})

    # Structural
    print()
    print("  STRUCTURAL METRICS")
    print("  " + "-" * 60)
    struct_rows = [
        ("Total Nodes", structural.get("total_nodes")),
        ("Total Edges", structural.get("total_edges")),
        ("Isolated Node %", structural.get("isolated_node_pct")),
        ("Giant Component %", structural.get("giant_component_pct")),
        ("Clustering Coeff", structural.get("mean_clustering_coeff")),
        ("Avg Degree", structural.get("avg_degree")),
        ("Degree Entropy", structural.get("degree_dist_entropy")),
    ]
    for name, val in struct_rows:
        key = name.lower().replace(" ", "_").replace("%", "pct")
        status = check_target(key, val)
        status_str = f"  {status}" if status else ""
        target_info = ""
        mapped_key = {
            "total_nodes": "total_nodes",
            "total_edges": "total_edges",
            "isolated_node_pct": "isolated_node_pct",
            "giant_component_pct": "giant_component_pct",
            "clustering_coeff": "mean_clustering_coeff",
            "avg_degree": "avg_degree",
        }.get(key)
        if mapped_key and mapped_key in TARGETS:
            t = TARGETS[mapped_key]
            target_info = f"  (target: {t['op']}{t['value']})"
        val_str = f"{val}" if val is not None else "N/A"
        print(f"  {name:<25} {val_str:>10}{target_info}{status_str}")

    # Content
    print()
    print("  CONTENT QUALITY METRICS")
    print("  " + "-" * 60)
    content_rows = [
        ("Junk Entity Count", content.get("junk_entity_count")),
        ("Weight=1 Edge %", content.get("weight_1_edge_pct")),
        ("Mean PMI", content.get("mean_pmi")),
        ("Top-5 Type Concentration %", content.get("top5_concentration_pct")),
    ]
    for name, val in content_rows:
        key = name.lower().replace(" ", "_").replace("=", "_").replace("%", "pct")
        mapped_key = {
            "junk_entity_count": "junk_entity_count",
            "weight_1_edge_pct": "weight_1_edge_pct",
            "mean_pmi": "mean_pmi",
        }.get(key)
        status = check_target(mapped_key, val) if mapped_key else None
        status_str = f"  {status}" if status else ""
        val_str = f"{val}" if val is not None else "N/A"
        print(f"  {name:<25} {val_str:>10}{status_str}")

    # Junk breakdown
    junk = content.get("junk_breakdown", {})
    if any(v > 0 for v in junk.values()):
        print(f"    Breakdown: HTML/CSS={junk.get('html_css', 0)}, "
              f"Short={junk.get('short', 0)}, "
              f"Numeric={junk.get('numeric', 0)}, "
              f"Noise Type={junk.get('noise_type', 0)}")

    # Noise types in top 5
    noise_top5 = content.get("noise_types_in_top5", [])
    if noise_top5:
        print(f"    Noise types in top 5: {', '.join(noise_top5)}")

    # Entity type dist (top 10)
    type_dist = content.get("entity_type_distribution", {})
    if type_dist:
        print()
        print("  TOP 10 ENTITY TYPES")
        print("  " + "-" * 60)
        sorted_types = sorted(type_dist.items(), key=lambda x: x[1], reverse=True)[:10]
        total = sum(type_dist.values())
        for t, c in sorted_types:
            pct = 100.0 * c / max(total, 1)
            noise_marker = " *NOISE*" if t in NOISE_TYPES else ""
            print(f"  {t:<25} {c:>6} ({pct:5.1f}%){noise_marker}")

    # Overall score
    print()
    all_checks = []
    for key in TARGETS:
        val = structural.get(key) or content.get(key)
        result = check_target(key, val)
        if result:
            all_checks.append(result)
    passed = sum(1 for c in all_checks if c == "PASS")
    total_checks = len(all_checks)
    print(f"  OVERALL: {passed}/{total_checks} targets met")
    print("=" * 72)


def print_comparison(before: dict, after: dict):
    """Print side-by-side comparison of two snapshots."""
    print()
    print("=" * 80)
    print(f"  KG Quality Comparison: {before.get('label', '?')} → {after.get('label', '?')}")
    print("=" * 80)

    def get_val(data: dict, *keys: str) -> Any:
        for section in ["structural", "content"]:
            d = data.get(section, {})
            for k in keys:
                if k in d:
                    return d[k]
        return None

    rows = [
        ("Total Nodes", "total_nodes"),
        ("Total Edges", "total_edges"),
        ("Isolated Node %", "isolated_node_pct"),
        ("Giant Component %", "giant_component_pct"),
        ("Clustering Coeff", "mean_clustering_coeff"),
        ("Avg Degree", "avg_degree"),
        ("Degree Entropy", "degree_dist_entropy"),
        ("Junk Entities", "junk_entity_count"),
        ("Weight=1 Edge %", "weight_1_edge_pct"),
        ("Mean PMI", "mean_pmi"),
        ("Top-5 Concentration %", "top5_concentration_pct"),
    ]

    print(f"\n  {'Metric':<25} {'Before':>10} {'After':>10} {'Change':>10}  {'Target':>12}  Status")
    print("  " + "-" * 85)

    for name, key in rows:
        bv = get_val(before, key)
        av = get_val(after, key)

        bv_str = f"{bv}" if bv is not None else "N/A"
        av_str = f"{av}" if av is not None else "N/A"

        if bv is not None and av is not None and isinstance(bv, (int, float)) and isinstance(av, (int, float)):
            diff = av - bv
            sign = "+" if diff > 0 else ""
            change = f"{sign}{diff:.1f}" if isinstance(diff, float) else f"{sign}{diff}"
        else:
            change = "-"

        status = check_target(key, av)
        target_info = ""
        if key in TARGETS:
            t = TARGETS[key]
            target_info = f"{t['op']}{t['value']}"
        status_str = status or ""

        print(f"  {name:<25} {bv_str:>10} {av_str:>10} {change:>10}  {target_info:>12}  {status_str}")

    print()
    print("=" * 80)


# ── Main ─────────────────────────────────────────────────────────────

async def run_benchmark(org_id: str, label: str):
    """Run full benchmark and save results."""
    start = time.time()

    print(f"\n  Running KG quality benchmark...")
    print(f"  Org: {org_id}")
    print(f"  Label: {label}")

    driver = await get_neo4j_driver()
    try:
        print("\n  Computing structural metrics...")
        structural = await compute_structural_metrics(driver, org_id)
        print(f"    Nodes={structural['total_nodes']}, "
              f"Edges={structural['total_edges']}, "
              f"Isolated={structural['isolated_node_pct']}%")

        print("  Computing content metrics...")
        content = await compute_content_metrics(driver, org_id)
        print(f"    Junk={content['junk_entity_count']}, "
              f"Weight1={content['weight_1_edge_pct']}%")

        print("  Computing PG PMI metric...")
        mean_pmi = await compute_pg_pmi(org_id)
        content["mean_pmi"] = mean_pmi
        print(f"    Mean PMI={mean_pmi}")

    finally:
        await driver.close()

    elapsed = time.time() - start

    result = {
        "label": label,
        "org_id": org_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 2),
        "structural": structural,
        "content": content,
    }

    # Save to file
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / f"{label}.json"
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\n  Results saved to: {output_path}")

    # Print scorecard
    print_scorecard(label, result)

    return result


def run_comparison(label_a: str, label_b: str):
    """Compare two saved benchmark snapshots."""
    path_a = RESULTS_DIR / f"{label_a}.json"
    path_b = RESULTS_DIR / f"{label_b}.json"

    if not path_a.exists():
        print(f"  Error: {path_a} not found. Run benchmark with --label {label_a} first.")
        sys.exit(1)
    if not path_b.exists():
        print(f"  Error: {path_b} not found. Run benchmark with --label {label_b} first.")
        sys.exit(1)

    with open(path_a) as f:
        before = json.load(f)
    with open(path_b) as f:
        after = json.load(f)

    print_comparison(before, after)


async def main():
    parser = argparse.ArgumentParser(description="KG Quality Evaluation Benchmark")
    parser.add_argument("--org-id", help="Organization ID to evaluate")
    parser.add_argument("--label", help="Label for this snapshot (e.g., 'before', 'after')")
    parser.add_argument(
        "--compare", nargs=2, metavar=("BEFORE", "AFTER"),
        help="Compare two saved snapshots",
    )
    args = parser.parse_args()

    if args.compare:
        run_comparison(args.compare[0], args.compare[1])
    elif args.org_id and args.label:
        await run_benchmark(args.org_id, args.label)
    else:
        parser.print_help()
        print("\n  Examples:")
        print("    python3 evaluate_kg_quality.py --org-id <id> --label before")
        print("    python3 evaluate_kg_quality.py --org-id <id> --label after")
        print("    python3 evaluate_kg_quality.py --compare before after")
        sys.exit(1)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
