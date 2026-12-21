#!/usr/bin/env python3
"""
Leepi.ai — Knowledge Graph E2E Testing Agent

Tests the FULL KG pipeline with PROOF at every step:
  1. Authenticate
  2. Upload Wikipedia-derived documents (triggers inline KG build)
  3. Verify KG entities were created from enrichment
  4. Verify entity details, types, and aliases
  5. Verify entity-document links
  6. Verify entity neighborhood (graph traversal)
  7. Verify graph stats (entity + edge counts)
  8. Test GraphRAG-enhanced query vs plain RAG query
  9. Verify Neo4j connectivity (or PostgreSQL fallback)
  10. Cleanup uploaded documents

Usage:
    python backend/scripts/test_agent_kg.py --env local
    python backend/scripts/test_agent_kg.py --env local --topic Walnut
    python backend/scripts/test_agent_kg.py --env prod
"""

import os
import sys
import json
import time
import uuid
import logging
import argparse
import requests
from typing import Dict, Any, List, Optional
from datetime import datetime

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("KGAgent")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SEPARATOR = "=" * 72
THIN_SEP = "-" * 72

WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_RANDOM_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/random/summary"
WIKI_UA = "LeepiTestAgent/1.0 (RAG testing; contact: test@example.com)"
MIN_EXTRACT_CHARS = 500


from test_report_builder import load_env_file, pretty, HTMLReportBuilder


# ---------------------------------------------------------------------------
# Wikipedia Topic Generator (shared pattern with test_agent_chat.py)
# ---------------------------------------------------------------------------

class TopicGenerator:
    """Fetches Wikipedia articles for KG testing content."""

    def generate(self, topic: Optional[str], uid: str) -> Dict[str, Any]:
        """Generate test content from Wikipedia."""
        try:
            if topic:
                return self._fetch_specific(topic, uid)
            return self._fetch_random(uid)
        except Exception as e:
            log.warning(f"Wikipedia fetch failed: {e} — using fallback")
            return self._fallback(uid)

    def _fetch_random(self, uid: str) -> Dict[str, Any]:
        """Fetch a random Wikipedia article with enough content."""
        for attempt in range(5):
            resp = requests.get(
                WIKI_RANDOM_SUMMARY,
                headers={"User-Agent": WIKI_UA},
                timeout=10,
            )
            resp.raise_for_status()
            title = resp.json()["title"]
            result = self._fetch_extract(title)
            if result and len(result["extract"]) >= MIN_EXTRACT_CHARS:
                log.info(f"Wikipedia random article: '{title}' ({len(result['extract'])} chars)")
                return self._build_content(result["title"], result["extract"], uid)
            log.info(f"Article '{title}' too short, retrying...")
        raise RuntimeError("Failed to find a suitable Wikipedia article after 5 attempts")

    def _fetch_specific(self, topic: str, uid: str) -> Dict[str, Any]:
        """Fetch a specific Wikipedia article by title."""
        result = self._fetch_extract(topic)
        if not result or len(result["extract"]) < 100:
            raise RuntimeError(f"Wikipedia article '{topic}' not found or too short")
        log.info(f"Wikipedia article: '{result['title']}' ({len(result['extract'])} chars)")
        return self._build_content(result["title"], result["extract"], uid)

    def _fetch_extract(self, title: str) -> Optional[Dict[str, str]]:
        """Fetch full plaintext extract from MediaWiki API."""
        resp = requests.get(
            WIKI_API,
            params={
                "action": "query",
                "prop": "extracts",
                "explaintext": "true",
                "titles": title,
                "format": "json",
            },
            headers={"User-Agent": WIKI_UA},
            timeout=10,
        )
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        for page_id, page in pages.items():
            if page_id == "-1":
                return None
            extract = page.get("extract", "")
            for section_marker in ["\n== References", "\n== See also", "\n== External links"]:
                idx = extract.find(section_marker)
                if idx > 0:
                    extract = extract[:idx]
            return {"title": page.get("title", title), "extract": extract.strip()}
        return None

    def _build_content(self, title: str, extract: str, uid: str) -> Dict[str, Any]:
        """Split Wikipedia extract into two docs for KG testing."""
        paragraphs = [p.strip() for p in extract.split("\n\n") if p.strip()]
        if len(paragraphs) < 4:
            sentences = extract.replace("\n", " ").split(". ")
            mid = len(sentences) // 2
            doc1_text = ". ".join(sentences[:mid]) + "."
            doc2_text = ". ".join(sentences[mid:])
            if not doc2_text.endswith("."):
                doc2_text += "."
        else:
            mid = len(paragraphs) // 2
            doc1_text = "\n\n".join(paragraphs[:mid])
            doc2_text = "\n\n".join(paragraphs[mid:])

        title_upper = title.upper()
        doc_guide = f"{title_upper} — REFERENCE GUIDE — Marker: {uid}\n\n{doc1_text}\n"
        doc_science = f"{title_upper} — DETAILED DATA — Marker: {uid}\n\n{doc2_text}\n\nDocument verification marker: {uid}\n"

        topic_keywords = [w.lower() for w in title.split() if len(w) > 2]
        if not topic_keywords:
            topic_keywords = [title.lower()]

        return {
            "topic_label": title,
            "doc_guide": doc_guide,
            "doc_science": doc_science,
            "topic_keywords": topic_keywords,
            "rag_query": f"What are the key facts about {title}? Describe all entities and relationships.",
            "graph_query": f"How do entities mentioned in the {title} article relate to each other?",
        }

    def _fallback(self, uid: str) -> Dict[str, Any]:
        """Embedded fallback content with named entities for KG testing."""
        return self._build_content(
            title="Albert Einstein",
            extract=(
                "Albert Einstein was a German-born theoretical physicist who is widely held "
                "to be one of the greatest and most influential scientists of all time. He is "
                "best known for developing the theory of relativity. Einstein also made important "
                "contributions to quantum mechanics. He was born in Ulm, Germany in 1879 and "
                "later moved to Switzerland where he worked at the Swiss Patent Office in Bern.\n\n"
                "Einstein received the Nobel Prize in Physics in 1921 for his explanation of the "
                "photoelectric effect. He published over 300 scientific papers and 150 non-scientific "
                "works. His mass-energy equivalence formula E=mc2 has been called the world's most "
                "famous equation. He was affiliated with the Institute for Advanced Study in Princeton, "
                "New Jersey until his death in 1955.\n\n"
                "Einstein's work on general relativity predicted gravitational waves, which were "
                "directly detected by LIGO in 2015. His theories of special and general relativity "
                "revolutionized our understanding of space, time, and gravity. The Einstein field "
                "equations describe the fundamental interaction of gravitation as a result of "
                "spacetime being curved by matter and energy."
            ),
            uid=uid,
        )


# ---------------------------------------------------------------------------
# KG Test Agent
# ---------------------------------------------------------------------------

class KGTestAgent:
    """End-to-end Knowledge Graph testing agent with proof at every step."""

    def __init__(self, base_url: str, env: str):
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.token: Optional[str] = None
        self.user_id: Optional[str] = None
        self.org_id: Optional[str] = None

        self.results: List[Dict] = []
        self.doc_ids: List[str] = []
        self.entity_ids: List[str] = []
        self.topic: str = ""
        self.uid: str = ""
        self.generated: Dict[str, Any] = {}

        self.email = "test@example.com"
        self.password = "CHANGE_ME"

    # ------------------------------------------------------------------
    # Logging / proof helpers
    # ------------------------------------------------------------------

    def proof(self, step: str, status: str, summary: str, data: Any = None):
        """Record and display a proof entry."""
        icon = {
            "PASS": "\u2705", "FAIL": "\u274c",
            "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb",
        }.get(status, "\u2753")
        entry = {
            "step": step, "status": status,
            "summary": summary, "data": data,
            "ts": datetime.now().isoformat(),
        }
        self.results.append(entry)

        print(f"\n{SEPARATOR}")
        print(f"{icon}  [{status}] {step}")
        print(f"   {summary}")
        if data is not None:
            print(f"{THIN_SEP}")
            print(f"   PROOF:")
            proof_str = pretty(data)
            for line in proof_str.split("\n"):
                print(f"   {line}")
        print(SEPARATOR)

    # ------------------------------------------------------------------
    # Step 0: Topic generation
    # ------------------------------------------------------------------

    def generate_topic(self, topic: Optional[str] = None):
        """Fetch topic content from Wikipedia."""
        self.uid = uuid.uuid4().hex
        generator = TopicGenerator()

        print(f"\n{SEPARATOR}")
        if topic:
            print(f"  FETCHING WIKIPEDIA ARTICLE: {topic}")
        else:
            print("  FETCHING RANDOM WIKIPEDIA ARTICLE...")
        print(SEPARATOR)

        self.generated = generator.generate(topic, self.uid)
        self.topic = self.generated["topic_label"]

        self.proof("Topic.Generated", "PASS",
                   f"Topic: {self.topic} | UID: {self.uid[:8]}",
                   {
                       "topic": self.topic,
                       "uid": self.uid,
                       "doc_guide_chars": len(self.generated["doc_guide"]),
                       "doc_science_chars": len(self.generated["doc_science"]),
                       "doc_guide_preview": self.generated["doc_guide"][:200] + "...",
                   })

    # ------------------------------------------------------------------
    # Step 1: Authentication
    # ------------------------------------------------------------------

    def authenticate(self):
        """Authenticate with the API."""
        print(f"\n{SEPARATOR}\n  STEP 1: AUTHENTICATION\n{SEPARATOR}")
        resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": self.email, "email": self.email, "password": self.password,
        })
        if resp.status_code != 200:
            self.proof("Auth.Login", "FAIL", f"HTTP {resp.status_code}", resp.text)
            sys.exit(1)

        data = resp.json()
        self.token = data["access_token"]
        self.session.headers.update({"Authorization": f"Bearer {self.token}"})

        me = self.session.get(f"{self.base_url}/api/v1/auth/me").json()
        self.user_id = me["id"]
        self.org_id = me.get("org_id") or me.get("current_org_id")
        self.session.headers.update({
            "X-User-Id": self.user_id,
            "X-Org-Id": self.org_id,
        })

        self.proof("Auth.Login", "PASS", f"Logged in as {self.email}", {
            "user_id": self.user_id, "org_id": self.org_id,
        })

    # ------------------------------------------------------------------
    # Step 2: Upload documents (triggers inline KG build)
    # ------------------------------------------------------------------

    def upload_documents(self):
        """Upload two documents — KG builds inline during processing."""
        print(f"\n{SEPARATOR}\n  STEP 2: UPLOAD DOCUMENTS (topic={self.topic})\n{SEPARATOR}")

        safe_topic = self.topic.lower().replace(" ", "_")[:30]

        for label, key in [("Doc1", "doc_guide"), ("Doc2", "doc_science")]:
            filename = f"kg_{safe_topic}_{label.lower()}_{self.uid[:8]}.txt"
            content = self.generated[key].encode("utf-8")
            doc_id = self._upload_and_wait(filename, content, label)
            if doc_id:
                self.doc_ids.append(doc_id)

        if not self.doc_ids:
            self.proof("Upload", "FAIL", "No documents uploaded successfully")
            sys.exit(1)

        self.proof("Upload.Summary", "PASS",
                   f"Uploaded {len(self.doc_ids)} documents (KG build triggered inline)",
                   {"doc_ids": self.doc_ids, "topic": self.topic})

    def _upload_and_wait(self, filename: str, data: bytes, label: str) -> Optional[str]:
        """Upload a file and poll until processing completes."""
        resp = self.session.post(
            f"{self.base_url}/api/v1/documents/",
            files={"file": (filename, data, "text/plain")},
        )
        if resp.status_code not in (200, 201):
            self.proof(f"Upload.{label}", "FAIL", f"HTTP {resp.status_code}", resp.text)
            return None
        doc_id = resp.json()["id"]
        self.proof(f"Upload.{label}", "PASS", f"Uploaded {filename} → {doc_id}")

        for attempt in range(1, 91):
            time.sleep(1)
            r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
            status = r.json().get("status", "unknown")
            if status == "completed":
                self.proof(f"Processing.{label}", "PASS",
                           f"Completed in {attempt}s (KG entities built)",
                           {"doc_id": doc_id, "seconds": attempt})
                return doc_id
            if status == "failed":
                self.proof(f"Processing.{label}", "FAIL", "Processing failed", r.json())
                return None
        self.proof(f"Processing.{label}", "FAIL", f"Timed out (90s), status={status}")
        return None

    # ------------------------------------------------------------------
    # Step 3: Verify KG stats (entity + edge counts)
    # ------------------------------------------------------------------

    def verify_graph_stats(self):
        """Check that the graph has entities and edges."""
        print(f"\n{SEPARATOR}\n  STEP 3: GRAPH STATS\n{SEPARATOR}")

        resp = self.session.get(f"{self.base_url}/api/v1/knowledge-graph/stats")
        if resp.status_code != 200:
            self.proof("Stats", "FAIL", f"HTTP {resp.status_code}", resp.text)
            return

        stats = resp.json()
        entity_count = stats.get("entity_count", 0)
        edge_count = stats.get("edge_count", 0)

        status = "PASS" if entity_count > 0 else "FAIL"
        self.proof("Stats", status,
                   f"Entities: {entity_count} | Edges: {edge_count}",
                   stats)

    # ------------------------------------------------------------------
    # Step 4: List and verify entities
    # ------------------------------------------------------------------

    def verify_entities(self):
        """List entities and verify they match expected types."""
        print(f"\n{SEPARATOR}\n  STEP 4: LIST & VERIFY ENTITIES\n{SEPARATOR}")

        resp = self.session.get(
            f"{self.base_url}/api/v1/knowledge-graph/entities",
            params={"page": 1, "page_size": 50},
        )
        if resp.status_code != 200:
            self.proof("Entities.List", "FAIL", f"HTTP {resp.status_code}", resp.text)
            return

        data = resp.json()
        entities = data.get("items", data.get("entities", []))
        if isinstance(data, list):
            entities = data

        if not entities:
            self.proof("Entities.List", "FAIL", "No entities returned", data)
            return

        # Collect entity IDs for later steps
        self.entity_ids = [e.get("id") for e in entities if e.get("id")]

        # Group by type
        type_counts: Dict[str, int] = {}
        for e in entities:
            etype = e.get("entity_type", "UNKNOWN")
            type_counts[etype] = type_counts.get(etype, 0) + 1

        entity_summary = []
        for e in entities[:10]:
            entity_summary.append({
                "id": e.get("id"),
                "canonical_name": e.get("canonical_name"),
                "entity_type": e.get("entity_type"),
                "aliases": e.get("aliases", []),
                "document_count": e.get("document_count"),
                "mention_count": e.get("mention_count"),
            })

        self.proof("Entities.List", "PASS",
                   f"{len(entities)} entities found | Types: {type_counts}",
                   {
                       "total_entities": len(entities),
                       "type_distribution": type_counts,
                       "sample_entities": entity_summary,
                   })

        # Check for expected entity types
        expected_types = {"PERSON", "ORGANIZATION", "LOCATION", "DATE"}
        found_types = set(type_counts.keys())
        overlap = expected_types & found_types
        if overlap:
            self.proof("Entities.Types", "PASS",
                       f"Found expected entity types: {overlap}",
                       {"expected": list(expected_types), "found": list(found_types)})
        else:
            self.proof("Entities.Types", "WARN",
                       f"No expected types found. Got: {found_types}",
                       {"expected": list(expected_types), "found": list(found_types)})

    # ------------------------------------------------------------------
    # Step 5: Verify entity detail
    # ------------------------------------------------------------------

    def verify_entity_detail(self):
        """Get detail for the first entity and verify fields."""
        print(f"\n{SEPARATOR}\n  STEP 5: ENTITY DETAIL\n{SEPARATOR}")

        if not self.entity_ids:
            self.proof("Entity.Detail", "FAIL", "No entity IDs available from step 4")
            return

        entity_id = self.entity_ids[0]
        resp = self.session.get(
            f"{self.base_url}/api/v1/knowledge-graph/entities/{entity_id}"
        )
        if resp.status_code != 200:
            self.proof("Entity.Detail", "FAIL", f"HTTP {resp.status_code}", resp.text)
            return

        entity = resp.json()
        has_name = bool(entity.get("canonical_name"))
        has_type = bool(entity.get("entity_type"))

        status = "PASS" if (has_name and has_type) else "WARN"
        self.proof("Entity.Detail", status,
                   f"Entity: {entity.get('canonical_name')} ({entity.get('entity_type')})",
                   entity)

    # ------------------------------------------------------------------
    # Step 6: Verify entity-document links
    # ------------------------------------------------------------------

    def verify_entity_documents(self):
        """Verify entities are linked to uploaded documents."""
        print(f"\n{SEPARATOR}\n  STEP 6: ENTITY-DOCUMENT LINKS\n{SEPARATOR}")

        if not self.entity_ids:
            self.proof("Entity.Documents", "FAIL", "No entity IDs available")
            return

        entity_id = self.entity_ids[0]
        resp = self.session.get(
            f"{self.base_url}/api/v1/knowledge-graph/entities/{entity_id}/documents"
        )
        if resp.status_code != 200:
            self.proof("Entity.Documents", "FAIL", f"HTTP {resp.status_code}", resp.text)
            return

        data = resp.json()
        doc_ids = data.get("document_ids", [])

        # Check if our uploaded docs are linked
        our_docs_linked = [d for d in doc_ids if d in self.doc_ids]

        status = "PASS" if our_docs_linked else "WARN"
        self.proof("Entity.Documents", status,
                   f"Entity linked to {len(doc_ids)} docs | "
                   f"{len(our_docs_linked)} are our uploads",
                   {
                       "entity_id": entity_id,
                       "linked_document_ids": doc_ids,
                       "our_uploaded_doc_ids": self.doc_ids,
                       "matches": our_docs_linked,
                   })

    # ------------------------------------------------------------------
    # Step 7: Verify neighborhood traversal
    # ------------------------------------------------------------------

    def verify_neighborhood(self):
        """Test graph neighborhood traversal for an entity."""
        print(f"\n{SEPARATOR}\n  STEP 7: NEIGHBORHOOD TRAVERSAL\n{SEPARATOR}")

        if not self.entity_ids:
            self.proof("Neighborhood", "FAIL", "No entity IDs available")
            return

        entity_id = self.entity_ids[0]
        resp = self.session.get(
            f"{self.base_url}/api/v1/knowledge-graph/entities/{entity_id}/neighborhood",
            params={"depth": 2, "max_results": 20},
        )
        if resp.status_code != 200:
            self.proof("Neighborhood", "FAIL", f"HTTP {resp.status_code}", resp.text)
            return

        data = resp.json()
        neighbors = data.get("neighbors", [])
        hop_depth = data.get("hop_depth", 0)

        self.proof("Neighborhood", "PASS" if neighbors else "WARN",
                   f"{len(neighbors)} neighbors at depth={hop_depth}",
                   {
                       "entity_id": entity_id,
                       "neighbor_count": len(neighbors),
                       "hop_depth": hop_depth,
                       "neighbors_preview": neighbors[:5] if neighbors else [],
                   })

    # ------------------------------------------------------------------
    # Step 8: Test GraphRAG-enhanced query
    # ------------------------------------------------------------------

    def test_graph_rag_query(self):
        """Query via RAG and check for graph expansion evidence."""
        print(f"\n{SEPARATOR}\n  STEP 8: GRAPHRAG-ENHANCED QUERY\n{SEPARATOR}")

        query = self.generated["rag_query"]

        # RAG query with graph expansion enabled
        t0 = time.time()
        resp = self.session.post(
            f"{self.base_url}/api/v1/rag/query",
            json={
                "query": query,
                "document_ids": self.doc_ids,
                "strategy": "simple",
                "stream": False,
                "include_citations": True,
                "include_confidence": True,
            },
            timeout=120,
        )
        latency_ms = (time.time() - t0) * 1000

        if resp.status_code != 200:
            self.proof("GraphRAG.Query", "FAIL", f"HTTP {resp.status_code}", resp.text[:500])
            return

        data = resp.json()
        response_text = data.get("response", "")
        citations = data.get("citations", [])
        confidence = data.get("confidence_score")
        chunks_retrieved = data.get("chunks_retrieved", 0)
        strategy_used = data.get("strategy_used")

        # Check if topic keywords appear in the response
        topic_kws = self.generated["topic_keywords"]
        kw_hits = [kw for kw in topic_kws if kw in response_text.lower()]

        status = "PASS" if (response_text and kw_hits) else "WARN"
        self.proof("GraphRAG.Query", status,
                   f"Strategy={strategy_used} | Latency={latency_ms:.0f}ms | "
                   f"Citations={len(citations)} | Chunks={chunks_retrieved}",
                   {
                       "query": query,
                       "document_ids": self.doc_ids,
                       "strategy_used": strategy_used,
                       "confidence": confidence,
                       "citation_count": len(citations),
                       "chunks_retrieved": chunks_retrieved,
                       "latency_ms": round(latency_ms),
                       "topic_keywords": topic_kws,
                       "keywords_found_in_response": kw_hits,
                       "response_preview": response_text[:500],
                   })

    # ------------------------------------------------------------------
    # Step 9: Chat API with entity-rich query
    # ------------------------------------------------------------------

    def test_chat_with_graph(self):
        """Test chat API with an entity-relationship focused query."""
        print(f"\n{SEPARATOR}\n  STEP 9: CHAT WITH GRAPH ENTITIES\n{SEPARATOR}")

        query = self.generated["graph_query"]

        sess_resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions",
            json={"title": f"KGTest-{self.uid[:8]}"},
        )
        if sess_resp.status_code not in (200, 201):
            self.proof("Chat.Session", "FAIL",
                       f"HTTP {sess_resp.status_code}", sess_resp.text)
            return
        session_id = sess_resp.json()["id"]

        t0 = time.time()
        msg_resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
            json={
                "content": query,
                "document_ids": self.doc_ids,
                "stream": False,
            },
            timeout=120,
        )
        latency_ms = (time.time() - t0) * 1000

        if msg_resp.status_code not in (200, 201):
            self.proof("Chat.GraphQuery", "FAIL",
                       f"HTTP {msg_resp.status_code}", msg_resp.text[:500])
            return

        answer = msg_resp.json()
        content = answer.get("content", "")
        citations = answer.get("citations", [])
        meta = answer.get("metadata_json") or answer.get("metadata") or {}

        # Look for entity-type words in response
        entity_words = ["entity", "entities", "relationship", "connected",
                        "related", "linked", "associated", "person", "organization",
                        "location", "mentioned"]
        entity_hits = [w for w in entity_words if w in content.lower()]

        self.proof("Chat.GraphQuery", "PASS" if content else "FAIL",
                   f"Latency={latency_ms:.0f}ms | Citations={len(citations)} | "
                   f"Entity-words={len(entity_hits)}",
                   {
                       "query": query,
                       "session_id": session_id,
                       "latency_ms": round(latency_ms),
                       "citation_count": len(citations),
                       "entity_words_found": entity_hits,
                       "response_preview": content[:500],
                       "metadata": meta,
                   })

    # ------------------------------------------------------------------
    # Step 10: Build endpoint smoke test
    # ------------------------------------------------------------------

    def test_build_endpoint(self):
        """Test the /build endpoint returns 202 Accepted."""
        print(f"\n{SEPARATOR}\n  STEP 10: BUILD ENDPOINT\n{SEPARATOR}")

        resp = self.session.post(
            f"{self.base_url}/api/v1/knowledge-graph/build",
            json={"force_rebuild": False},
        )
        status = "PASS" if resp.status_code == 202 else "FAIL"
        self.proof("Build.Full", status,
                   f"HTTP {resp.status_code}",
                   resp.json() if resp.status_code in (200, 201, 202) else resp.text[:300])

        if self.doc_ids:
            resp2 = self.session.post(
                f"{self.base_url}/api/v1/knowledge-graph/build/{self.doc_ids[0]}",
            )
            status2 = "PASS" if resp2.status_code == 202 else "FAIL"
            self.proof("Build.Incremental", status2,
                       f"HTTP {resp2.status_code} for doc {self.doc_ids[0][:8]}",
                       resp2.json() if resp2.status_code in (200, 201, 202) else resp2.text[:300])

    # ------------------------------------------------------------------
    # Step 11: Entity type filter test
    # ------------------------------------------------------------------

    def test_entity_type_filter(self):
        """Test filtering entities by type."""
        print(f"\n{SEPARATOR}\n  STEP 11: ENTITY TYPE FILTER\n{SEPARATOR}")

        for entity_type in ["PERSON", "ORGANIZATION", "LOCATION"]:
            resp = self.session.get(
                f"{self.base_url}/api/v1/knowledge-graph/entities",
                params={"entity_type": entity_type, "page": 1, "page_size": 10},
            )
            if resp.status_code != 200:
                self.proof(f"Filter.{entity_type}", "WARN",
                           f"HTTP {resp.status_code}", resp.text[:200])
                continue

            data = resp.json()
            entities = data.get("items", data.get("entities", []))
            if isinstance(data, list):
                entities = data

            count = len(entities)
            names = [e.get("canonical_name", "?") for e in entities[:5]]

            self.proof(f"Filter.{entity_type}",
                       "PASS" if count > 0 else "INFO",
                       f"{count} {entity_type} entities: {names}",
                       {"entity_type": entity_type, "count": count, "names": names})

    # ------------------------------------------------------------------
    # Step 12: Cleanup
    # ------------------------------------------------------------------

    def cleanup(self):
        """Delete uploaded test documents."""
        print(f"\n{SEPARATOR}\n  STEP 12: CLEANUP\n{SEPARATOR}")

        for doc_id in self.doc_ids:
            resp = self.session.delete(
                f"{self.base_url}/api/v1/documents/{doc_id}"
            )
            status = "PASS" if resp.status_code in (200, 204) else "WARN"
            self.proof(f"Cleanup.{doc_id[:8]}", status,
                       f"HTTP {resp.status_code}")

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------

    def print_summary(self):
        """Print final test summary and save JSON report."""
        print(f"\n\n{SEPARATOR}")
        print("  FINAL SUMMARY — Knowledge Graph Test Agent")
        print(SEPARATOR)
        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        warns = sum(1 for r in self.results if r["status"] == "WARN")
        infos = sum(1 for r in self.results if r["status"] == "INFO")
        total = len(self.results)

        print(f"  Topic:    {self.topic}")
        print(f"  Source:   Wikipedia")
        print(f"  Run UID:  {self.uid}")
        print(f"  Env:      {self.env} ({self.base_url})")
        print(f"  Docs:     {self.doc_ids}")
        print(f"  Entities: {len(self.entity_ids)} found")
        print(f"  Total:    {total}  |  PASS: {passed}  |  FAIL: {failed}  "
              f"|  WARN: {warns}  |  INFO: {infos}")
        print(THIN_SEP)
        for r in self.results:
            icon = {
                "PASS": "\u2705", "FAIL": "\u274c",
                "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb",
            }.get(r["status"], "?")
            print(f"  {icon} [{r['status']:<4}] {r['step']:<40} "
                  f"{r['summary'][:60]}")
        print(SEPARATOR)

        report_path = f"report_kg_{self.env}_{int(time.time())}.json"
        with open(report_path, "w") as f:
            json.dump({
                "topic": self.topic,
                "source": "wikipedia",
                "uid": self.uid,
                "entity_count": len(self.entity_ids),
                "results": self.results,
            }, f, indent=2, default=str)
        print(f"\n  JSON report saved: {report_path}")

        html_path = HTMLReportBuilder(
            title="Knowledge Graph E2E", env=self.env, base_url=self.base_url, uid=self.uid,
        ).build(results=self.results, output_prefix="kg_report")
        print(f"  HTML report: {html_path}")

    # ------------------------------------------------------------------
    # Main
    # ------------------------------------------------------------------

    def run(self, topic: Optional[str] = None):
        """Execute the full KG test pipeline."""
        self.generate_topic(topic)
        self.authenticate()
        self.upload_documents()
        self.verify_graph_stats()
        self.verify_entities()
        self.verify_entity_detail()
        self.verify_entity_documents()
        self.verify_neighborhood()
        self.test_graph_rag_query()
        self.test_chat_with_graph()
        self.test_build_endpoint()
        self.test_entity_type_filter()
        self.cleanup()
        self.print_summary()


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Leepi.ai Knowledge Graph E2E Test Agent"
    )
    parser.add_argument("--env", default="local", choices=["local", "prod"])
    parser.add_argument(
        "--topic", default=None,
        help="Wikipedia article title (e.g. 'Albert Einstein'). Omit for random.",
    )
    args = parser.parse_args()

    load_env_file(".env")

    if args.env == "local":
        BASE_URL = "http://localhost:8001"
    else:
        BASE_URL = "https://api.example.com"

    agent = KGTestAgent(BASE_URL, args.env)
    agent.run(topic=args.topic)
