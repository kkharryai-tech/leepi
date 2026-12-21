"""
Golden dataset for HTMLReportBuilder tests.

Contains realistic proof entries from each of the 16 JSON-only test agents.
Every data dict pattern (response_content, citations_full, timing, metadata,
entities, chunks, status_codes, endpoint tables, nested dicts) is represented
so test assertions can verify the builder renders them correctly.

Each constant is a list of proof entry dicts:
    {"step": str, "status": str, "summary": str, "data": dict|None, "ts": str}
"""

# ---------------------------------------------------------------------------
# 1. Chat Agent — richest data (response_content, citations_full, metadata_full, timing)
# ---------------------------------------------------------------------------

GOLDEN_CHAT = [
    {
        "step": "Auth.Login",
        "status": "PASS",
        "summary": "Logged in as test@example.com",
        "data": {
            "user_id": "c3195fdf-2c4d-446c-9cd0-afd44dcfd07b",
            "org_id": "676cce55-acde-45ee-b2f0-0d3a71c47717",
        },
        "ts": "2026-03-03T10:00:01.000000",
    },
    {
        "step": "Upload.Guide",
        "status": "INFO",
        "summary": "Uploaded test_walnut_guide.txt (2,847 bytes)",
        "data": {
            "filename": "test_walnut_guide.txt",
            "doc_id": "e82a024a-45b3-4059-963a-29c43e7fbc0b",
            "size_bytes": 2847,
        },
        "ts": "2026-03-03T10:00:05.000000",
    },
    {
        "step": "Processing.Guide",
        "status": "PASS",
        "summary": "Completed in 4s (4 attempts)",
        "data": {
            "doc_id": "e82a024a-45b3-4059-963a-29c43e7fbc0b",
            "seconds": 4,
        },
        "ts": "2026-03-03T10:00:09.000000",
    },
    {
        "step": "Enrichment.Guide",
        "status": "PASS",
        "summary": "8 chunks, metadata present",
        "data": {
            "doc_id": "e82a024a-45b3-4059-963a-29c43e7fbc0b",
            "chunk_count": 8,
            "chunks": [
                {
                    "chunk_id": "abc-001",
                    "text_preview": "The walnut tree (Juglans regia) is a deciduous tree native to...",
                    "metadata_json_FULL": {
                        "entities_person": [],
                        "entities_org": ["USDA"],
                        "entities_location": ["Central Asia", "California"],
                        "keywords": ["walnut", "juglans regia", "deciduous"],
                        "detected_vertical": "general",
                    },
                    "chunk_index_in_doc": 0,
                    "token_count": 312,
                },
                {
                    "chunk_id": "abc-002",
                    "text_preview": "Walnuts are rich in omega-3 fatty acids, particularly alpha-linolenic...",
                    "metadata_json_FULL": {
                        "entities_person": [],
                        "entities_org": ["FDA"],
                        "entities_location": [],
                        "keywords": ["omega-3", "alpha-linolenic acid", "nutrition"],
                        "detected_vertical": "general",
                    },
                    "chunk_index_in_doc": 1,
                    "token_count": 287,
                },
            ],
        },
        "ts": "2026-03-03T10:00:10.000000",
    },
    {
        "step": "Chat.simple.PROOF",
        "status": "PASS",
        "summary": "Strategy=simple | Latency=1842ms | Citations=2 | Confidence=0.82",
        "data": {
            "query_sent": "What are the health benefits of walnuts?",
            "document_ids_sent": ["e82a024a-45b3-4059-963a-29c43e7fbc0b"],
            "strategy_requested": "simple",
            "strategy_actually_used": "simple",
            "model_used": "llama-3.3-70b-versatile",
            "latency_ms": 1842,
            "confidence_score": 0.82,
            "citation_count": 2,
            "response_content": (
                "Walnuts offer several significant health benefits based on the provided sources:\n\n"
                "1. **Rich in Omega-3 Fatty Acids**: Walnuts are an excellent source of alpha-linolenic "
                "acid (ALA), a plant-based omega-3 fatty acid. ALA has been linked to reduced inflammation "
                "and improved cardiovascular health [1, Source 1: test_walnut_guide].\n\n"
                "2. **Heart Health**: Regular walnut consumption has been associated with lower LDL "
                "cholesterol levels and reduced risk of heart disease. The FDA has approved a qualified "
                "health claim for walnuts regarding heart disease risk reduction [2, Source 1: test_walnut_guide].\n\n"
                "3. **Brain Function**: The polyphenols and vitamin E in walnuts may support cognitive "
                "function and protect against neurodegenerative diseases.\n\n"
                "4. **Antioxidant Properties**: Walnuts contain high levels of antioxidants, including "
                "ellagic acid and vitamin E, which help combat oxidative stress."
            ),
            "citations_full": [
                {
                    "title": "test_walnut_guide",
                    "text": "Walnuts are rich in omega-3 fatty acids, particularly alpha-linolenic acid (ALA). "
                            "Regular consumption has been linked to improved cardiovascular health and reduced "
                            "inflammation. The FDA has approved a qualified health claim.",
                    "relevance_score": 0.91,
                    "document_id": "e82a024a-45b3-4059-963a-29c43e7fbc0b",
                    "chunk_index": 1,
                },
                {
                    "title": "test_walnut_guide",
                    "text": "The walnut tree produces edible seeds enclosed in a hard shell. These seeds are "
                            "nutritionally dense, containing proteins, healthy fats, fiber, and various minerals "
                            "including manganese, copper, and phosphorus.",
                    "relevance_score": 0.73,
                    "document_id": "e82a024a-45b3-4059-963a-29c43e7fbc0b",
                    "chunk_index": 0,
                },
            ],
            "metadata_full": {
                "strategy_used": "simple",
                "model_used": "llama-3.3-70b-versatile",
                "confidence_score": 0.82,
                "tokens_used": 847,
                "chunks_retrieved": 5,
                "chunks_used": 2,
                "retrieval_latency_ms": 423,
                "generation_latency_ms": 1312,
                "cache_hit": False,
                "spell_corrected": False,
            },
        },
        "ts": "2026-03-03T10:00:15.000000",
    },
    {
        "step": "Chat.multi_hop.PROOF",
        "status": "PASS",
        "summary": "Strategy=multi_hop | Latency=3214ms | Citations=3 | Confidence=0.88",
        "data": {
            "query_sent": "How do walnut growing conditions in California compare to Central Asia?",
            "document_ids_sent": ["e82a024a-45b3-4059-963a-29c43e7fbc0b"],
            "strategy_requested": "multi_hop",
            "strategy_actually_used": "multi_hop",
            "model_used": "llama-3.3-70b-versatile",
            "latency_ms": 3214,
            "confidence_score": 0.88,
            "citation_count": 3,
            "response_content": (
                "Walnut growing conditions differ significantly between California and Central Asia:\n\n"
                "**California**: The primary walnut-growing region in the US, with Mediterranean climate "
                "providing hot, dry summers and mild, wet winters ideal for walnut cultivation. The Central "
                "Valley accounts for over 99% of US walnut production [1].\n\n"
                "**Central Asia**: The native range of Juglans regia spans from the Balkans through Central "
                "Asia to western China. Wild walnut forests in Kyrgyzstan represent some of the oldest "
                "remaining populations, adapted to continental climate with cold winters [2, 3]."
            ),
            "citations_full": [
                {
                    "title": "test_walnut_guide",
                    "text": "California's Central Valley is the world's leading walnut production region...",
                    "relevance_score": 0.94,
                    "document_id": "e82a024a-45b3-4059-963a-29c43e7fbc0b",
                    "chunk_index": 3,
                },
                {
                    "title": "test_walnut_guide",
                    "text": "The walnut tree originated in Central Asia, with wild forests in Kyrgyzstan...",
                    "relevance_score": 0.87,
                    "document_id": "e82a024a-45b3-4059-963a-29c43e7fbc0b",
                    "chunk_index": 0,
                },
                {
                    "title": "test_walnut_guide",
                    "text": "Continental climates with cold stratification periods produce harder shells...",
                    "relevance_score": 0.61,
                    "document_id": "e82a024a-45b3-4059-963a-29c43e7fbc0b",
                    "chunk_index": 5,
                },
            ],
            "metadata_full": {
                "strategy_used": "multi_hop",
                "model_used": "llama-3.3-70b-versatile",
                "confidence_score": 0.88,
                "tokens_used": 1203,
                "chunks_retrieved": 8,
                "chunks_used": 3,
                "retrieval_latency_ms": 891,
                "generation_latency_ms": 2105,
                "cache_hit": False,
                "hops": 2,
            },
        },
        "ts": "2026-03-03T10:00:20.000000",
    },
    {
        "step": "RAG.Direct",
        "status": "PASS",
        "summary": "Direct RAG query: strategy=simple, latency=1523ms, citations=2",
        "data": {
            "query": "What nutrients are found in walnuts?",
            "strategy_requested": "simple",
            "strategy_used": "simple",
            "model_used": "llama-3.1-8b-instant",
            "response": "Walnuts contain omega-3 fatty acids, protein, fiber, manganese, copper, and phosphorus.",
            "citations": [
                {"title": "test_walnut_guide", "text": "...", "relevance_score": 0.85},
            ],
            "confidence_score": 0.79,
            "chunks_retrieved": 5,
            "chunks_used": 2,
            "retrieval_latency_ms": 312,
            "generation_latency_ms": 1098,
            "total_latency_ms": 1523,
            "tokens_used": 423,
        },
        "ts": "2026-03-03T10:00:25.000000",
    },
    {
        "step": "Memory.Summary",
        "status": "PASS",
        "summary": "Conversation memory: recall=OK, followup=OK, total_latency=4521ms",
        "data": {
            "recall_passed": True,
            "followup_passed": True,
            "total_latency_ms": 4521,
            "session_id": "sess-abc-123",
        },
        "ts": "2026-03-03T10:00:30.000000",
    },
]


# ---------------------------------------------------------------------------
# 2. Intelligence Agent — entities, keywords, classification
# ---------------------------------------------------------------------------

GOLDEN_INTELLIGENCE = [
    {
        "step": "Auth.Login",
        "status": "PASS",
        "summary": "Logged in as test@example.com",
        "data": {"user_id": "c3195fdf", "org_id": "676cce55"},
        "ts": "2026-03-03T10:01:00.000000",
    },
    {
        "step": "EntityExtraction.Contract",
        "status": "PASS",
        "summary": "42 entities extracted in 1,230ms",
        "data": {
            "doc_id": "doc-intel-001",
            "total_entities": 42,
            "latency_ms": 1230,
            "entity_types_found": ["PERSON", "ORG", "DATE", "MONEY", "GPE", "LAW"],
            "entities_by_type": {
                "PERSON": ["John Smith", "Jane Doe", "Robert Johnson"],
                "ORG": ["Acme Corporation", "BigCo Inc.", "USDA"],
                "DATE": ["January 15, 2026", "March 1, 2025", "December 31, 2024"],
                "MONEY": ["$50,000", "$125,000", "$1,200,000"],
                "GPE": ["New York", "California", "Delaware"],
                "LAW": ["Section 409A", "ERISA"],
            },
        },
        "ts": "2026-03-03T10:01:10.000000",
    },
    {
        "step": "Classification.Contract",
        "status": "PASS",
        "summary": "Classified as 'legal' with 0.94 confidence",
        "data": {
            "doc_id": "doc-intel-001",
            "latency_ms": 5,
            "detected_category": "legal",
            "confidence": 0.94,
            "classification_metadata": {
                "classifier": "setfit",
                "model": "BAAI/bge-small-en-v1.5",
                "all_scores": {"legal": 0.94, "finance": 0.03, "general": 0.02, "healthcare": 0.01},
            },
        },
        "ts": "2026-03-03T10:01:11.000000",
    },
    {
        "step": "Enrichment.Metadata",
        "status": "PASS",
        "summary": "Full enrichment metadata for doc-intel-001",
        "data": {
            "doc_id": "doc-intel-001",
            "entity_types": ["PERSON", "ORG", "DATE", "MONEY", "GPE", "LAW"],
            "keywords": ["employment agreement", "non-compete", "severance", "stock options", "vesting schedule"],
            "detected_vertical": "legal",
            "auto_summary_preview": "Employment agreement between John Smith and Acme Corporation, effective January 15, 2026. Key terms include $125,000 base salary, stock options with 4-year vesting, non-compete clause covering California and New York.",
        },
        "ts": "2026-03-03T10:01:12.000000",
    },
]


# ---------------------------------------------------------------------------
# 3. Knowledge Graph Agent — graph stats, entity lists, neighborhood
# ---------------------------------------------------------------------------

GOLDEN_KG = [
    {
        "step": "Auth.Login",
        "status": "PASS",
        "summary": "Logged in",
        "data": {"user_id": "c3195fdf", "org_id": "676cce55"},
        "ts": "2026-03-03T10:02:00.000000",
    },
    {
        "step": "Stats",
        "status": "PASS",
        "summary": "KG: 547 entities, 1,203 edges",
        "data": {
            "entity_count": 547,
            "edge_count": 1203,
            "type_distribution": {
                "PERSON": 89, "ORG": 124, "GPE": 67, "DATE": 45,
                "CONCEPT": 112, "PRODUCT": 34, "EVENT": 22, "OTHER": 54,
            },
        },
        "ts": "2026-03-03T10:02:05.000000",
    },
    {
        "step": "Entities.List",
        "status": "PASS",
        "summary": "547 entities across 8 types",
        "data": {
            "total_entities": 547,
            "type_distribution": {
                "PERSON": 89, "ORG": 124, "GPE": 67, "CONCEPT": 112,
            },
            "sample_entities": [
                {"id": "ent-001", "canonical_name": "Walnut", "entity_type": "CONCEPT",
                 "aliases": ["English walnut", "Juglans regia"], "document_count": 3, "mention_count": 47},
                {"id": "ent-002", "canonical_name": "California", "entity_type": "GPE",
                 "aliases": ["CA", "State of California"], "document_count": 5, "mention_count": 23},
                {"id": "ent-003", "canonical_name": "USDA", "entity_type": "ORG",
                 "aliases": ["United States Department of Agriculture"], "document_count": 2, "mention_count": 8},
            ],
        },
        "ts": "2026-03-03T10:02:10.000000",
    },
    {
        "step": "Neighborhood",
        "status": "PASS",
        "summary": "Walnut neighborhood: 12 neighbors at depth 2",
        "data": {
            "entity_id": "ent-001",
            "neighbor_count": 12,
            "hop_depth": 2,
            "neighbors_preview": [
                {"name": "California", "type": "GPE", "edge_type": "LOCATED_IN", "weight": 0.85},
                {"name": "Omega-3", "type": "CONCEPT", "edge_type": "CONTAINS", "weight": 0.92},
                {"name": "USDA", "type": "ORG", "edge_type": "REGULATED_BY", "weight": 0.67},
                {"name": "Central Asia", "type": "GPE", "edge_type": "ORIGINATES_FROM", "weight": 0.78},
            ],
        },
        "ts": "2026-03-03T10:02:15.000000",
    },
    {
        "step": "GraphRAG.Query",
        "status": "PASS",
        "summary": "GraphRAG: 3 citations, 1847ms, confidence=0.85",
        "data": {
            "query": "What is the relationship between walnuts and heart health?",
            "document_ids": ["e82a024a"],
            "strategy_used": "multi_hop",
            "confidence": 0.85,
            "citation_count": 3,
            "chunks_retrieved": 6,
            "latency_ms": 1847,
            "topic_keywords": ["walnut", "heart", "cardiovascular", "omega-3"],
            "keywords_found_in_response": ["walnut", "heart", "omega-3"],
            "response_preview": "Walnuts have been extensively studied for their cardiovascular benefits. The omega-3 fatty acids in walnuts help reduce LDL cholesterol...",
        },
        "ts": "2026-03-03T10:02:20.000000",
    },
]


# ---------------------------------------------------------------------------
# 4. Defensive Agent — auth responses, status codes, error bodies
# ---------------------------------------------------------------------------

GOLDEN_DEFENSIVE = [
    {
        "step": "Auth.Login",
        "status": "PASS",
        "summary": "Logged in as test@example.com",
        "data": {"user_id": "c3195fdf", "org_id": "676cce55"},
        "ts": "2026-03-03T10:03:00.000000",
    },
    {
        "step": "T1.BillingAuth",
        "status": "PASS",
        "summary": "All billing endpoints require auth",
        "data": {
            "/api/v1/billing/subscription": {"status_code": 401, "blocked": True},
            "/api/v1/billing/quota": {"status_code": 401, "blocked": True},
            "/api/v1/billing/invoices": {"status_code": 401, "blocked": True},
            "/api/v1/billing/payments": {"status_code": 401, "blocked": True},
            "/api/v1/billing/payment-methods": {"status_code": 401, "blocked": True},
        },
        "ts": "2026-03-03T10:03:05.000000",
    },
    {
        "step": "T5.DebugRemoved",
        "status": "PASS",
        "summary": "Debug endpoint returned 404",
        "data": {"status_code": 404, "removed": True},
        "ts": "2026-03-03T10:03:10.000000",
    },
    {
        "step": "T7.ErrorSanitized",
        "status": "PASS",
        "summary": "Error response status=422, leaks=none",
        "data": {
            "status_code": 422,
            "leaks_found": [],
            "body_preview": '{"detail":[{"type":"enum","loc":["query","period_type"],"msg":"Input should be \'hourly\', \'daily\', \'weekly\' or \'monthly\'","input":"invalid_period"}]}',
        },
        "ts": "2026-03-03T10:03:15.000000",
    },
    {
        "step": "T9.WsErrorSanitized",
        "status": "WARN",
        "summary": "websocket-client not installed, skipping WS test",
        "data": None,
        "ts": "2026-03-03T10:03:20.000000",
    },
    {
        "step": "T11.ChatE2E",
        "status": "PASS",
        "summary": "Chat response length=285",
        "data": {
            "response_preview": "The Eiffel Tower is a wrought-iron lattice tower located on the Champ de Mars in Paris, France.",
            "latency_ms": 2341,
        },
        "ts": "2026-03-03T10:03:25.000000",
    },
]


# ---------------------------------------------------------------------------
# 5. Medical Agent — NER entities, spell corrections, ref packs
# ---------------------------------------------------------------------------

GOLDEN_MEDICAL = [
    {
        "step": "Auth.Login",
        "status": "PASS",
        "summary": "Logged in",
        "data": {"user_id": "c3195fdf", "org_id": "676cce55"},
        "ts": "2026-03-03T10:04:00.000000",
    },
    {
        "step": "Intel.MedicalEntities.e82a",
        "status": "PASS",
        "summary": "Found 8 drugs, 5 diseases from medical document",
        "data": {
            "drugs_found": ["metformin", "insulin", "lisinopril", "atorvastatin", "aspirin", "omeprazole", "amlodipine", "metoprolol"],
            "diseases_found": ["diabetes mellitus type 2", "hypertension", "hyperlipidemia", "GERD", "coronary artery disease"],
            "drugs_expected": ["metformin", "insulin", "lisinopril"],
        },
        "ts": "2026-03-03T10:04:10.000000",
    },
    {
        "step": "RAG.Medical.Q1",
        "status": "PASS",
        "summary": "Medical RAG query: 3 sources, 2341ms",
        "data": {
            "query": "What medications are prescribed for type 2 diabetes?",
            "corrected_query": "What medications are prescribed for type 2 diabetes?",
            "strategy": "multi_hop",
            "answer_preview": "Based on the medical records, the primary medications prescribed for type 2 diabetes include metformin (first-line therapy), insulin (for advanced cases), and lisinopril for associated hypertension management.",
            "expected_terms": ["metformin", "insulin"],
            "terms_found_in_answer": ["metformin", "insulin", "lisinopril"],
            "source_count": 3,
            "latency_ms": 2341,
        },
        "ts": "2026-03-03T10:04:15.000000",
    },
    {
        "step": "RefPacks.Registry",
        "status": "PASS",
        "summary": "10 total packs, ~539K estimated vectors",
        "data": {
            "original_packs": 7,
            "new_medical_packs": 3,
            "total_est_vectors": 539000,
        },
        "ts": "2026-03-03T10:04:20.000000",
    },
]


# ---------------------------------------------------------------------------
# 6. Performance Agent — latency, concurrency, memory
# ---------------------------------------------------------------------------

GOLDEN_PERFORMANCE = [
    {
        "step": "Health.Check",
        "status": "PASS",
        "summary": "All components healthy",
        "data": {"status": "healthy", "version": "1.42.0", "latency_ms": 45},
        "ts": "2026-03-03T10:05:00.000000",
    },
    {
        "step": "RAG.Concurrent",
        "status": "PASS",
        "summary": "10 concurrent queries: 0 failed, avg 1523ms",
        "data": {
            "concurrent_count": 10,
            "total_queries": 10,
            "failed_count": 0,
            "avg_latency_ms": 1523,
            "max_latency_ms": 3847,
            "latency_ms": 3847,
        },
        "ts": "2026-03-03T10:05:10.000000",
    },
    {
        "step": "Upload.Performance",
        "status": "PASS",
        "summary": "14-page PDF processed in 8,234ms",
        "data": {
            "file_size_bytes": 1_245_678,
            "processing_time_ms": 8234,
            "peak_memory_mb": 412.5,
            "latency_ms": 8234,
        },
        "ts": "2026-03-03T10:05:20.000000",
    },
    {
        "step": "Chat.E2E",
        "status": "PASS",
        "summary": "3 messages in session, avg 1,892ms",
        "data": {
            "session_id": "sess-perf-001",
            "message_count": 3,
            "total_latency_ms": 5676,
            "per_message_avg_ms": 1892,
            "latency_ms": 5676,
        },
        "ts": "2026-03-03T10:05:30.000000",
    },
]


# ---------------------------------------------------------------------------
# 7. Index Agent — DB indexes, EXPLAIN plans, write perf
# ---------------------------------------------------------------------------

GOLDEN_INDEX = [
    {
        "step": "DB.Connection",
        "status": "PASS",
        "summary": "Connected to railway PostgreSQL",
        "data": {"db_host": "monorail.proxy.rlwy.net", "db_name": "railway", "connection_time_ms": 123},
        "ts": "2026-03-03T10:06:00.000000",
    },
    {
        "step": "Indexes.Summary",
        "status": "PASS",
        "summary": "84 indexes, 45.2 MB total",
        "data": {
            "total_index_count": 84,
            "total_size_bytes": 47_408_742,
            "avg_index_size_bytes": 564_390,
            "index_to_data_ratio": 0.43,
        },
        "ts": "2026-03-03T10:06:05.000000",
    },
    {
        "step": "EXPLAIN.Plan.rag_query",
        "status": "PASS",
        "summary": "RAG chunk lookup uses index scan, 2.3ms",
        "data": {
            "query": "SELECT * FROM document_chunks WHERE document_id = $1 ORDER BY chunk_index",
            "estimated_rows": 15,
            "index_used": "idx_document_chunks_document_id",
            "execution_time_ms": 2.3,
            "latency_ms": 2.3,
        },
        "ts": "2026-03-03T10:06:10.000000",
    },
    {
        "step": "WritePerformance.INSERT",
        "status": "PASS",
        "summary": "100 inserts in 234ms (427 rows/s)",
        "data": {
            "insert_count": 100,
            "time_ms": 234,
            "rows_per_second": 427.4,
            "latency_ms": 234,
        },
        "ts": "2026-03-03T10:06:15.000000",
    },
]


# ---------------------------------------------------------------------------
# 8. Resilience Agent — fallback behavior, recovery
# ---------------------------------------------------------------------------

GOLDEN_RESILIENCE = [
    {
        "step": "Hybrid.Search",
        "status": "PASS",
        "summary": "Hybrid search: semantic=5, bm25=3, combined=6",
        "data": {
            "query": "walnut growing conditions",
            "semantic_results": 5,
            "bm25_results": 3,
            "hybrid_combined": 6,
            "failed_branch": None,
            "latency_ms": 892,
        },
        "ts": "2026-03-03T10:07:00.000000",
    },
    {
        "step": "Reranker.Cohere",
        "status": "PASS",
        "summary": "Reranked 8 chunks in 312ms",
        "data": {
            "query": "nutritional value of walnuts",
            "chunk_count": 8,
            "reranked_count": 5,
            "latency_ms": 312,
            "timeout_triggered": False,
        },
        "ts": "2026-03-03T10:07:05.000000",
    },
    {
        "step": "Chat.Full.Pipeline",
        "status": "PASS",
        "summary": "Full pipeline: 285 chars, 2 citations, 2134ms",
        "data": {
            "query": "Summarize the key facts about walnuts",
            "response_content": "Walnuts (Juglans regia) are nutritionally dense tree nuts native to Central Asia. Key facts: rich in omega-3 ALA, contain 15g protein per 100g, high in antioxidants (ellagic acid, vitamin E). California produces 99% of US supply. The FDA recognizes qualified heart health claims.",
            "citation_count": 2,
            "latency_ms": 2134,
            "strategy_used": "simple",
        },
        "ts": "2026-03-03T10:07:10.000000",
    },
]


# ---------------------------------------------------------------------------
# 9. Research Agent — sessions, queries, report generation
# ---------------------------------------------------------------------------

GOLDEN_RESEARCH = [
    {
        "step": "Auth.Login",
        "status": "PASS",
        "summary": "Logged in",
        "data": {"user_id": "c3195fdf", "org_id": "676cce55"},
        "ts": "2026-03-03T10:08:00.000000",
    },
    {
        "step": "Research.Query.1",
        "status": "PASS",
        "summary": "Research query: 4 sources, 2,845ms",
        "data": {
            "query": "What are the primary walnut cultivars grown commercially?",
            "strategy_used": "multi_hop",
            "sources_count": 4,
            "latency_ms": 2845,
            "response_preview": "The primary commercial walnut cultivars include Chandler (most widely planted, ~50% of California acreage), Howard, Hartley, Tulare, and Vina. Chandler is preferred for its light kernel color and consistent yields...",
        },
        "ts": "2026-03-03T10:08:05.000000",
    },
    {
        "step": "Report.Generate",
        "status": "PASS",
        "summary": "Report generated: 'Walnut Cultivation Overview'",
        "data": {
            "report_title": "Walnut Cultivation Overview",
            "generation_latency_ms": 4523,
            "latency_ms": 4523,
        },
        "ts": "2026-03-03T10:08:10.000000",
    },
]


# ---------------------------------------------------------------------------
# 10. Testing Agent (Bookkeeper) — infrastructure, RAG strategies, cache
# ---------------------------------------------------------------------------

GOLDEN_BOOKKEEPER = [
    {
        "step": "Infrastructure.DB",
        "status": "PASS",
        "summary": "PostgreSQL connected (23ms)",
        "data": {"status": "healthy", "latency_ms": 23},
        "ts": "2026-03-03T10:09:00.000000",
    },
    {
        "step": "Infrastructure.Qdrant",
        "status": "PASS",
        "summary": "Qdrant: 2 collections (45ms)",
        "data": {"status": "healthy", "collection_count": 2, "latency_ms": 45},
        "ts": "2026-03-03T10:09:01.000000",
    },
    {
        "step": "Infrastructure.Redis",
        "status": "PASS",
        "summary": "Redis connected (12ms)",
        "data": {"status": "healthy", "latency_ms": 12},
        "ts": "2026-03-03T10:09:02.000000",
    },
    {
        "step": "RAG.Simple",
        "status": "PASS",
        "summary": "Simple strategy: 1,234ms, 2 citations, confidence=0.81",
        "data": {
            "strategy": "simple",
            "latency_ms": 1234,
            "response_length": 342,
            "citation_count": 2,
            "confidence_score": 0.81,
        },
        "ts": "2026-03-03T10:09:05.000000",
    },
    {
        "step": "RAG.MultiHop",
        "status": "PASS",
        "summary": "Multi-hop: 2,847ms, 2 hops, 8 chunks",
        "data": {
            "strategy": "multi_hop",
            "latency_ms": 2847,
            "hops": 2,
            "total_chunks_retrieved": 8,
        },
        "ts": "2026-03-03T10:09:10.000000",
    },
    {
        "step": "SemanticCache.Cold",
        "status": "PASS",
        "summary": "Cold cache: 1,456ms",
        "data": {"latency_ms": 1456, "cache_hit": False},
        "ts": "2026-03-03T10:09:15.000000",
    },
    {
        "step": "SemanticCache.Warm",
        "status": "PASS",
        "summary": "Warm cache: 89ms (93.9% faster)",
        "data": {"latency_ms": 89, "cache_hit": True, "latency_reduction_pct": 93.9},
        "ts": "2026-03-03T10:09:16.000000",
    },
    {
        "step": "Intelligence.KeyBERT",
        "status": "PASS",
        "summary": "5 keywords in 312ms",
        "data": {
            "keyword_count": 5,
            "latency_ms": 312,
            "top_keywords": ["walnut cultivation", "omega-3 fatty acids", "California agriculture", "tree nut nutrition", "Juglans regia"],
        },
        "ts": "2026-03-03T10:09:20.000000",
    },
    {
        "step": "HybridTier.SimpleQuery",
        "status": "PASS",
        "summary": "Simple query used fast model",
        "data": {"model_used": "llama-3.1-8b-instant", "tokens_used": 234},
        "ts": "2026-03-03T10:09:25.000000",
    },
    {
        "step": "HybridTier.ComplexQuery",
        "status": "PASS",
        "summary": "Complex query used smart model",
        "data": {"model_used": "llama-3.3-70b-versatile", "tokens_used": 891},
        "ts": "2026-03-03T10:09:30.000000",
    },
]


# ---------------------------------------------------------------------------
# 11. Custom Workflows Agent
# ---------------------------------------------------------------------------

GOLDEN_CUSTOM_WORKFLOWS = [
    {
        "step": "CustomWorkflow.Create",
        "status": "PASS",
        "summary": "Created workflow 'Test Summary Pipeline' with 3 steps",
        "data": {
            "workflow_id": "wf-custom-001",
            "workflow_name": "Test Summary Pipeline",
            "step_count": 3,
        },
        "ts": "2026-03-03T10:10:00.000000",
    },
    {
        "step": "CustomWorkflow.Execute",
        "status": "PASS",
        "summary": "Execution started",
        "data": {"execution_id": "exec-001", "status": "running"},
        "ts": "2026-03-03T10:10:05.000000",
    },
    {
        "step": "CustomWorkflow.Poll",
        "status": "PASS",
        "summary": "Completed in 12,345ms",
        "data": {
            "execution_id": "exec-001",
            "status": "completed",
            "execution_time_ms": 12345,
            "latency_ms": 12345,
        },
        "ts": "2026-03-03T10:10:20.000000",
    },
    {
        "step": "CustomWorkflow.Result",
        "status": "PASS",
        "summary": "5 sections generated",
        "data": {
            "section_count": 5,
            "sections_by_type": {"header": 1, "text": 2, "key_value": 1, "table": 1},
        },
        "ts": "2026-03-03T10:10:25.000000",
    },
]


# ---------------------------------------------------------------------------
# 12. NL Workflows Agent
# ---------------------------------------------------------------------------

GOLDEN_NL_WORKFLOWS = [
    {
        "step": "NL.Generate",
        "status": "PASS",
        "summary": "Generated workflow from: 'Create a study guide about walnuts'",
        "data": {
            "prompt": "Create a study guide about walnuts",
            "generated_workflow_id": "wf-nl-001",
            "workflow_definition": {
                "name": "Walnut Study Guide",
                "agents": ["retriever", "generator"],
                "steps": [
                    {"agent": "retriever", "config": {"query_template": "walnut facts"}},
                    {"agent": "generator", "config": {"template": "metadata_aware", "use_rag_context": True}},
                ],
            },
        },
        "ts": "2026-03-03T10:11:00.000000",
    },
    {
        "step": "NL.Result",
        "status": "PASS",
        "summary": "8 sections, 92% completeness",
        "data": {
            "section_count": 8,
            "sections": [
                {"type": "header", "title": "Walnut Study Guide"},
                {"type": "text", "content": "Overview of walnut biology and nutrition..."},
                {"type": "flashcard", "cards": [{"front": "What family does walnut belong to?", "back": "Juglandaceae"}]},
            ],
            "completeness_pct": 92,
        },
        "ts": "2026-03-03T10:11:10.000000",
    },
]


# ---------------------------------------------------------------------------
# 13. Synthetic Workflows Agent — golden test assertions
# ---------------------------------------------------------------------------

GOLDEN_SYNTHETIC = [
    {
        "step": "general/document_summary/report/golden",
        "status": "PASS",
        "summary": "6/6 section types present, 100% type coverage",
        "data": {
            "actual_sections": 6,
            "golden_sections": 6,
            "type_coverage": 1.0,
            "types_present": ["header", "text", "key_value", "table", "metric", "list"],
            "types_missing": [],
            "execution_time_ms": 8432,
            "total_time_ms": 12567,
        },
        "ts": "2026-03-03T10:12:00.000000",
    },
    {
        "step": "healthcare/medical_report/clinical_note/golden",
        "status": "FAIL",
        "summary": "4/6 section types present, 67% coverage — missing: checklist, alert",
        "data": {
            "actual_sections": 4,
            "golden_sections": 6,
            "type_coverage": 0.67,
            "types_present": ["header", "text", "key_value", "table"],
            "types_missing": ["checklist", "alert"],
            "field_failures": [
                {"type": "checklist", "fields_ok": False, "missing": ["items"]},
                {"type": "alert", "fields_ok": False, "missing": ["severity", "message"]},
            ],
            "field_checks": [
                {"type": "header", "fields_ok": True, "missing": []},
                {"type": "text", "fields_ok": True, "missing": []},
            ],
            "execution_time_ms": 9876,
            "total_time_ms": 14321,
        },
        "ts": "2026-03-03T10:12:05.000000",
    },
]


# ---------------------------------------------------------------------------
# All golden datasets combined — for testing the builder with mixed input
# ---------------------------------------------------------------------------

ALL_GOLDEN_DATASETS = {
    "chat": GOLDEN_CHAT,
    "intelligence": GOLDEN_INTELLIGENCE,
    "kg": GOLDEN_KG,
    "defensive": GOLDEN_DEFENSIVE,
    "medical": GOLDEN_MEDICAL,
    "performance": GOLDEN_PERFORMANCE,
    "index": GOLDEN_INDEX,
    "resilience": GOLDEN_RESILIENCE,
    "research": GOLDEN_RESEARCH,
    "bookkeeper": GOLDEN_BOOKKEEPER,
    "custom_workflows": GOLDEN_CUSTOM_WORKFLOWS,
    "nl_workflows": GOLDEN_NL_WORKFLOWS,
    "synthetic": GOLDEN_SYNTHETIC,
}
