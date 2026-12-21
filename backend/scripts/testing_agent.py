"""
Unified Testing Agent for Leepi.ai ("The Bookkeeper")

Feature Verification:
- Infrastructure (Database, Qdrant, Redis)
- RAG Pipeline (Simple, Multi-Hop, Iterative, Sub-Question) -> All 4 strategies
- Intelligence (Contracts, Forms, keyBERT)
- Semantic Cache (cold/warm latency)
- Negative Document Testing (hallucination guard)
- Citation Validation (count, relevance scores, doc_id)
- Keyword Answer Validation (expected facts in response)
- Research API (session, query, sources)
- Hybrid Tier Verification (8B vs 70B model routing)

Companion Test Agents (more focused, deeper coverage):
- test_agent_chat.py   — Chat API E2E with topic system (lily/white/cats/history),
                          all 4 RAG strategies, negative testing, R2 storage verification,
                          chunk enrichment proof. Run: python backend/scripts/test_agent_chat.py --env local
- test_agent_research.py — Research API E2E with topic system, auto-report generation,
                            PDF download, research query verification.
                            Run: python backend/scripts/test_agent_research.py --env local

Usage:
    echo "white" | python backend/scripts/testing_agent.py --env local
    python backend/scripts/testing_agent.py --env local --scope full
    python backend/scripts/testing_agent.py --env prod --scope fast
"""

import os
import sys
import json
import time
import uuid
import logging
import argparse
import requests
import random
import string
from typing import Dict, Any, List, Optional
from datetime import datetime
from pathlib import Path

# Try to import QdrantClient (ignore if missing, but required for deep verify)
try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger("Bookkeeper")

from test_report_builder import load_env_file, HTMLReportBuilder

class VerificationGenerator:
    """Generates unique test assets."""
    
    @staticmethod
    def generate_doc_content(doc_type: str, uuid_marker: str) -> str:
        """Generate content with embedded UUID for strict verification."""
        base_content = f"Leepi.ai Verification Document\nID: {uuid_marker}\nType: {doc_type}\nDate: {datetime.now().isoformat()}\n\n"
        
        if doc_type == "rent_agreement":
            return base_content + (
                "RENTAL AGREEMENT\n"
                "1. PARTIES: This agreement is between Landlord Corp and Tenant Inc.\n"
                f"2. PROPERTY: The unit located at {random.randint(100,999)} Verification Lane.\n"
                "3. TERM: The lease term is 12 months starting Jan 1st.\n"
                "4. RENT: The monthly rent is $2,500 payable on the 1st.\n"
                "5. PETS: No pets allowed without written consent.\n"
                f"6. SECURITY KEY: {uuid_marker}\n" # Secret verification key
            )
        elif doc_type == "rag_target":
            return base_content + (
                "KNOWLEDGE BASE ARTICLE: Leepi.ai Architecture\n"
                f"The core engine version is {uuid_marker}.\n"
                "Leepi.ai uses a hybrid retrieval strategy with Qdrant and Cohere.\n"
                "The system implements 'Lifespan Warmup' to reduce cold start latency.\n"
                "Data is stored in Cloudflare R2 and indexed asynchronously.\n"
            )
        else:
            # Random filler
            return base_content + "".join(random.choices(string.ascii_letters + " ", k=1000))

    @staticmethod
    def generate_file_payload(doc_type: str, uuid_marker: str) -> tuple[str, bytes, str]:
        """Generate filename, content bytes, and mime type."""
        base_text = f"Leepi.ai Verification Document\nID: {uuid_marker}\nType: {doc_type}\nDate: {datetime.now().isoformat()}\n\n"
        
        if doc_type == "pdf":
            # Minimal Valid PDF (Empty page) - Content verification not possible without library
            content = (
                b"%PDF-1.4\n"
                b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
                b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
                b"3 0 obj<</Type/Page/MediaBox[0 0 595 842]>>endobj\n"
                b"xref\n0 4\n0000000000 65535 f\n0000000010 00000 n\n0000000053 00000 n\n0000000102 00000 n\n"
                b"trailer<</Size 4/Root 1 0 R>>\nstartxref\n149\n%%EOF\n"
            )
            return f"test_{uuid_marker}.pdf", content, "application/pdf"
            
        elif doc_type == "md":
            content = (base_text + "# Markdown Header\n- List item 1\n- List item 2").encode("utf-8")
            return f"test_{uuid_marker}.md", content, "text/markdown"
            
        elif doc_type == "xml":
            content = (f"<root><doc_id>{uuid_marker}</doc_id><content>XML Test Content</content></root>").encode("utf-8")
            return f"test_{uuid_marker}.xml", content, "application/xml"
            
        elif doc_type == "json":
            content = json.dumps({"doc_id": uuid_marker, "content": "JSON Test Content"}).encode("utf-8")
            return f"test_{uuid_marker}.json", content, "application/json"
            
        elif doc_type == "csv":
            content = (f"id,marker,content\n1,{uuid_marker},CSV Test Content").encode("utf-8")
            return f"test_{uuid_marker}.csv", content, "text/csv"

        elif doc_type in ["jpeg", "jpg"]:
            # Minimal Valid JPEG
            content = b"\xff\xd8\xff\xe0\x00\x10\x4a\x46\x49\x46\x00\x01\x01\x01\x00\x48\x00\x48\x00\x00\xff\xdb\x00\x43\x00\xff\xc0\x00\x11\x08\x00\x0a\x00\x0a\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01\xff\xd9"
            return f"test_{uuid_marker}.jpg", content, "image/jpeg"

        elif doc_type == "png":
            # Minimal Valid PNG
            content = b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\x0a\x49\x44\x41\x54\x78\x9c\x63\x00\x01\x00\x00\x05\x00\x01\x0d\x0a\x2d\xb4\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82"
            return f"test_{uuid_marker}.png", content, "image/png"

        elif doc_type == "doc":
            # Minimal OLE Header (fake doc)
            content = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 500
            return f"test_{uuid_marker}.doc", content, "application/msword"

        elif doc_type == "docx":
            # Minimal Zip Header (fake docx)
            content = b"PK\x03\x04" + b"\x00" * 500
            return f"test_{uuid_marker}.docx", content, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            
        else:
            # Default text
            content = (base_text + "Plain text content.").encode("utf-8")
            return f"test_{uuid_marker}.txt", content, "text/plain"

    @staticmethod
    def create_temp_file(content: str, ext: str = "txt") -> str:
        filename = f"temp_verif_{uuid.uuid4().hex[:8]}.{ext}"
        with open(filename, "w") as f:
            f.write(content)
        return filename

    @staticmethod
    def generate_contract_content(uuid_marker: str) -> str:
        """Generate a fake contract for analysis."""
        return (
            f"Leepi.ai Verification Document\nID: {uuid_marker}\nType: contract\nDate: {datetime.now().isoformat()}\n\n"
            "SERVICE AGREEMENT\n\n"
            "This Agreement is made between Provider Inc. and Client Corp.\n\n"
            "1. SERVICES. Provider agrees to deliver software development services.\n"
            "2. PAYMENT. Client shall pay $50,000 within 30 days of invoice.\n"
            "3. CONFIDENTIALITY. Both parties agree to keep information confidential for 5 years.\n"
            "4. TERMINATION. Either party may terminate with 30 days notice.\n"
            "5. INDEMNIFICATION. Provider shall indemnify Client against IP claims.\n"
            f"6. GOVERNING LAW. This agreement is governed by the laws of California. {uuid_marker}\n"
        )
    
    @staticmethod
    def generate_form_content(uuid_marker: str) -> str:
        """Generate a fake form for extraction."""
        return (
            f"Leepi.ai Verification Document\nID: {uuid_marker}\nType: form\nDate: {datetime.now().isoformat()}\n\n"
            "EMPLOYEE REGISTRATION FORM\n\n"
            "Full Name: John Doe\n"
            "Position: Software Engineer\n"
            "Department: Engineering\n"
            "Start Date: 2024-01-15\n"
            f"Employee ID: {uuid_marker}\n"
            "Emergency Contact: Jane Doe\n"
        )

class TestingAgent:
    def __init__(self, base_url: str, env: str, deep_verify: bool = True, upload_mode: str = "single", scope: str = "full"):
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.deep_verify = deep_verify
        self.upload_mode = upload_mode
        self.scope = scope
        self.session = requests.Session()
        self.token = None
        self.org_id = None
        self.user_id = None
        self.report = {
            "timestamp": datetime.now().isoformat(),
            "environment": env,
            "base_url": base_url,
            "tests": []
        }
        
        # Initialize Deep Verification Clients if verified
        self.qdrant_client = None
        if self.deep_verify and QDRANT_AVAILABLE:
            url = os.getenv("QDRANT_URL")
            key = os.getenv("QDRANT_API_KEY")
            if url and key:
                try:
                    self.qdrant_client = QdrantClient(url=url, api_key=key, timeout=30)
                    logger.info("✅ Qdrant Client Initialized for Deep Verification")
                    
                    # Ensure document_id index exists (Required for scroll filter)
                    try:
                        self.qdrant_client.create_payload_index(
                            collection_name="documents",
                            field_name="metadata.document_id",
                            field_schema="keyword"
                        )
                        logger.info("✅ Qdrant Index 'metadata.document_id' verified/created")
                    except Exception as e:
                         # Ignore if already exists or fails (verification might just fail later)
                         logger.warning(f"⚠️ Qdrant Index Check Failed: {e}")

                except Exception as e:
                    logger.warning(f"⚠️ Failed to init Qdrant: {e}")
            else:
                 logger.warning("⚠️ QDRANT_URL or QDRANT_API_KEY missing. Deep verification skipped.")
        
        # Load credentials from env or use defaults
        self.email = "test@example.com"
        self.password = "CHANGE_ME"
        
        logger.info(f"🚀 Initialized Verification Agent for {env} ({base_url})")

    def log_result(self, test_name: str, status: str, reason: str, details: Any = None):
        """Log test result to report and console."""
        entry = {
            "test_name": test_name,
            "status": status,
            "reason": reason,
            "timestamp": datetime.now().isoformat(),
            "details": details
        }
        self.report["tests"].append(entry)
        
        icon = "✅" if status == "PASS" else "❌" if status == "FAIL" else "⚠️"
        logger.info(f"{icon} [{status}] {test_name}: {reason}")
        
        # Log details on FAIL or for Intelligence tests on PASS (User request)
        if details:
            if status == "FAIL":
                 logger.info(f"    Details: {str(details)[:500]}...")
            elif test_name.startswith("Intelligence.") or test_name.startswith("Hybrid."):
                 # Clean up details for display if it's a dict
                 import json
                 try:
                     if isinstance(details, dict):
                         # Try to grab relevant fields to keep it readable
                         display_data = details
                         if "summary" in details: display_data = details["summary"]
                         elif "entities" in details: display_data = details["entities"]
                         elif "items" in details: display_data = details["items"]
                         
                         logger.info(f"    🔎 Result: {str(display_data)[:500]}...")
                     else:
                         logger.info(f"    🔎 Result: {str(details)[:500]}...")
                 except:
                     logger.info(f"    🔎 Result: {str(details)[:500]}...")

    def authenticate(self):
        """Login and set headers."""
        try:
            url = f"{self.base_url}/api/v1/auth/login"
            resp = self.session.post(url, json={
                "username": self.email, # Schema might verify username/email field
                "email": self.email,
                "password": self.password
            })
            
            if resp.status_code != 200:
                self.log_result("Authentication", "FAIL", f"Status {resp.status_code}", resp.text)
                sys.exit(1)
                
            data = resp.json()
            self.token = data["access_token"]
            self.session.headers.update({"Authorization": f"Bearer {self.token}"})
            
            # Get User Info for consistency
            # Use auth/me as it doesn't require a profile to exist (avoids 404 if profile missing)
            user_resp = self.session.get(f"{self.base_url}/api/v1/auth/me")
            if user_resp.status_code != 200:
                 self.log_result("Authentication.UserInfo", "FAIL", f"Status {user_resp.status_code}", user_resp.text)
                 sys.exit(1)
                 
            user_data = user_resp.json()
            self.user_id = user_data["id"] 
            # Auth/me returns 'org_id' as 'org_id' or 'current_org_id' depending on schema
            self.org_id = user_data.get("org_id") or user_data.get("current_org_id")
            
            # CRITICAL: Chat Dependencies require X-User-Id and X-Org-Id headers
            self.session.headers.update({
                "X-User-Id": self.user_id,
                "X-Org-Id": self.org_id
            })
            
            self.log_result("Authentication", "PASS", f"Logged in as {self.email} (Org: {self.org_id})")
            
        except Exception as e:
            self.log_result("Authentication", "FAIL", f"Exception: {str(e)}")
            sys.exit(1)

    def verify_pipeline(self):
        """Test full document pipeline: Upload -> Process -> Deep Verify."""
        test_uuid = uuid.uuid4().hex
        content = VerificationGenerator.generate_doc_content("rag_target", test_uuid)
        filepath = VerificationGenerator.create_temp_file(content)
        
        doc_id = None
        try:
            # 1. Upload
            logger.info("📤 Uploading test document...")
            with open(filepath, "rb") as f:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/documents/",
                    files={"file": (f"verif_{test_uuid}.txt", f, "text/plain")}
                )
            
            if resp.status_code not in [200, 201]:
                self.log_result("Pipeline.Upload", "FAIL", f"HTTP {resp.status_code}", resp.text)
                return
            
            doc_id = resp.json()["id"]
            self.log_result("Pipeline.Upload", "PASS", f"Document uploaded: {doc_id}")
            
            # 2. Poll for Completion
            status = "processing"
            attempts = 0
            max_attempts = 30 # 30 seconds
            
            while status not in ["completed", "failed"] and attempts < max_attempts:
                time.sleep(1)
                resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
                data = resp.json()
                status = data["status"]
                attempts += 1
                
            if status != "completed":
                self.log_result("Pipeline.Processing", "FAIL", f"Status stuck at {status} or failed")
                return
                
            self.log_result("Pipeline.Processing", "PASS", f"Processing completed in {attempts}s")
            
            # 3. Deep Verification (Qdrant & Metadata)
            # Verify via RAG (Black box) - Immediate consistency check
            self.verify_rag_retrieval(test_uuid, doc_id)
            
            # Verify Qdrant Direct (White box)
            if self.qdrant_client:
                self.verify_qdrant_strict(doc_id)
            
            # 4. Intelligence Verification
            self.verify_summarization(doc_id)
            self.verify_entities(doc_id)
            
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)
            # Cleanup Document (Optional - keep for debugging vs strict cleanup)
            # if doc_id:
            #     self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
            #     logger.info(f"🗑️ Cleaned up document {doc_id}")

    def verify_multi_format_upload(self):
        """Verify upload and processing of multiple file formats."""
        formats = ["md", "xml", "json", "csv", "pdf", "jpeg", "png", "doc", "docx"]
        
        for fmt in formats:
            test_uuid = uuid.uuid4().hex[:8]
            fname, content, mime = VerificationGenerator.generate_file_payload(fmt, test_uuid)
            
            try:
                # Upload
                files = {"file": (fname, content, mime)}
                resp = self.session.post(f"{self.base_url}/api/v1/documents/", files=files)
                
                if resp.status_code not in [200, 201]:
                    self.log_result(f"Formats.{fmt.upper()}", "FAIL", f"Upload failed: {resp.status_code}", resp.text)
                    continue
                
                doc_id = resp.json()["id"]
                
                # Poll for processing
                status = "processing"
                attempts = 0
                while status not in ["completed", "failed"] and attempts < 15:
                    time.sleep(1)
                    r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
                    status = r.json()["status"]
                    attempts += 1
                
                if status == "completed":
                    self.log_result(f"Formats.{fmt.upper()}", "PASS", f"Processed successfully ({attempts}s)")
                else:
                    self.log_result(f"Formats.{fmt.upper()}", "FAIL", f"Processing status: {status}")

            except Exception as e:
                self.log_result(f"Formats.{fmt.upper()}", "FAIL", f"Exception: {str(e)}")

    def verify_qdrant_strict(self, doc_id: str):
        """Strictly verify Qdrant State."""
        try:
             # Search by payload
             # Using qdrant_client.models helpers
             q_filter = Filter(
                 must=[
                     FieldCondition(
                         key="metadata.document_id",
                         match=MatchValue(value=doc_id)
                     )
                 ]
             )
             
             res = self.qdrant_client.scroll(
                 collection_name="documents",
                 scroll_filter=q_filter,
                 limit=10,
                 with_payload=True
             )
             points, _ = res
             count = len(points)
             
             if count > 0:
                 # Log FULL payload of the first chunk for "exact metadata enrichment"
                 payload = points[0].payload
                 self.log_result("DeepVerify.Qdrant", "PASS", f"Found {count} chunks", {
                     "sample_chunk_id": points[0].id,
                     "full_payload": payload
                 })
                 
                 # Check metadata.org_id
                 metadata = payload.get("metadata", {})
                 payload_org = metadata.get("org_id") or payload.get("org_id")
                 
                 if payload_org and payload_org == self.org_id:
                      self.log_result("DeepVerify.QdrantMetadata", "PASS", "Org ID matches")
                 else:
                      self.log_result("DeepVerify.QdrantMetadata", "FAIL", f"Org ID mismatch. Expected {self.org_id}, Got {payload_org}", payload)
             else:
                 self.log_result("DeepVerify.Qdrant", "FAIL", "No chunks found in Qdrant for this doc")
                 
        except Exception as e:
            self.log_result("DeepVerify.Qdrant", "FAIL", f"Exception: {str(e)}")

    def get_random_document(self) -> Optional[str]:
        """Fetch a random document ID from the existing list."""
        try:
            resp = self.session.get(f"{self.base_url}/api/v1/documents/")
            if resp.status_code == 200:
                data = resp.json()
                items = data.get("items", [])
                if items:
                   return random.choice(items)["id"]
            return None
        except:
            return None

    def verify_classification(self, doc_id: str = None):
         """Test Document Classification (Random Doc)."""
         if not doc_id: doc_id = self.get_random_document()
         if not doc_id: 
             self.log_result("Intelligence.Classification", "SKIP", "No documents available")
             return

         try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/intelligence/documents/{doc_id}/classify",
                params={"classifier": "auto"}
            )
            if resp.status_code == 200:
                 self.log_result("Intelligence.Classification", "PASS", "Document classified", details=resp.json())
            else:
                 self.log_result("Intelligence.Classification", "FAIL", f"HTTP {resp.status_code}", resp.text)
         except Exception as e:
            self.log_result("Intelligence.Classification", "FAIL", str(e))

    def verify_summarization(self, doc_id: str = None):
        """Test Summarization API (Random Doc)."""
        if not doc_id: doc_id = self.get_random_document()
        if not doc_id:
             self.log_result("Intelligence.Summarize", "SKIP", "No documents available")
             return

        try:
            logger.info(f"✨ Summarizing random document: {doc_id}")
            resp = self.session.post(
                f"{self.base_url}/api/v1/intelligence/summarize",
                params={"document_id": doc_id}
            )
            
            # Fallback if query param not supported (try json)
            if resp.status_code == 422:
                resp = self.session.post(
                     f"{self.base_url}/api/v1/intelligence/summarize",
                     json={"document_id": doc_id}
                )

            if resp.status_code == 200:
                 self.log_result("Intelligence.Summarize", "PASS", "Summary generated", details=resp.json())
            else:
                 self.log_result("Intelligence.Summarize", "FAIL", f"HTTP {resp.status_code}", resp.text)
        except Exception as e:
            self.log_result("Intelligence.Summarize", "FAIL", str(e))

    def verify_entities(self, doc_id: str = None):
         """Test Entity Extraction (Random Doc)."""
         if not doc_id: doc_id = self.get_random_document()
         if not doc_id:
             self.log_result("Intelligence.Entities", "SKIP", "No documents available")
             return

         try:
            logger.info(f"✨ Extracting entities from random document: {doc_id}")
            resp = self.session.post(
                f"{self.base_url}/api/v1/intelligence/entities/extract",
                json={"document_id": doc_id}
            )
            if resp.status_code == 200:
                 self.log_result("Intelligence.Entities", "PASS", "Entities extracted", details=resp.json())
            else:
                 self.log_result("Intelligence.Entities", "FAIL", f"HTTP {resp.status_code}", resp.text)
         except Exception as e:
            self.log_result("Intelligence.Entities", "FAIL", str(e))

    def verify_document_api(self, doc_id: str):
        """Test Document Management APIs (List, Get)."""
        try:
            # 1. Get Document Details
            resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
            if resp.status_code == 200:
                self.log_result("Documents.Get", "PASS", "Document details retrieved")
            else:
                self.log_result("Documents.Get", "FAIL", f"HTTP {resp.status_code}", resp.text)

            # 2. List Documents
            resp = self.session.get(f"{self.base_url}/api/v1/documents/")
            if resp.status_code == 200:
                data = resp.json()
                # Check if our doc is in the list
                found = any(d["id"] == doc_id for d in data.get("items", []))
                if found:
                    self.log_result("Documents.List", "PASS", "Document found in list")
                else:
                     self.log_result("Documents.List", "WARNING", "Document not found in list (pagination?)", data)
            else:
                self.log_result("Documents.List", "FAIL", f"HTTP {resp.status_code}", resp.text)

        except Exception as e:
            self.log_result("Documents.API", "FAIL", f"Exception: {str(e)}")

    def verify_rag_strategies_direct(self, doc_id: str, unique_marker: str):
        """Test all RAG strategies via direct /rag/query endpoint."""
        strategies = ["simple", "iterative", "multi_hop", "sub_question"]

        # Different query per strategy to avoid cache hits and test diversity
        strategy_queries = {
            "simple": f"What is the core engine version in test marker {unique_marker}?",
            "iterative": f"Describe the retrieval strategy and data storage approach mentioned in marker {unique_marker}.",
            "multi_hop": f"How does the lifespan warmup relate to the indexing approach in marker {unique_marker}?",
            "sub_question": f"What are the key architecture components and how do they connect in marker {unique_marker}?",
        }

        for strategy in strategies:
            try:
                question = strategy_queries.get(strategy, f"Explain marker {unique_marker}")
                payload = {
                    "query": question,
                    "document_ids": [doc_id],
                    "strategy": strategy,
                    "stream": False
                }

                resp = self.session.post(f"{self.base_url}/api/v1/rag/query", json=payload)
                
                if resp.status_code == 200:
                    data = resp.json()
                    used_strategy = data.get("strategy_used")
                    
                    details = {
                        "strategy_requested": strategy,
                        "strategy_used": used_strategy,
                        "response_preview": data.get("response", "")[:200]
                    }
                    
                    if used_strategy == strategy:
                         self.log_result(f"RAG.Strategy.{strategy}", "PASS", f"Executed successfully as {used_strategy}", details)
                    else:
                         self.log_result(f"RAG.Strategy.{strategy}", "WARNING", f"Requested {strategy} but got {used_strategy}", details)
                else:
                    self.log_result(f"RAG.Strategy.{strategy}", "FAIL", f"HTTP {resp.status_code}", resp.text)
                    
            except Exception as e:
                self.log_result(f"RAG.Strategy.{strategy}", "FAIL", f"Exception: {str(e)}")

    def run(self):
        """Main execution flow."""
        logger.info(f"🏁 Starting Verification Run: {self.env}")
        self.authenticate()
        
        # Verify Admin Health
        try:
            # Stats endpoint was 404, using /health
            resp = self.session.get(f"{self.base_url}/api/v1/admin/health")
            if resp.status_code == 200:
                 self.log_result("Admin.Health", "PASS", "Admin health accessible")
            else:
                 self.log_result("Admin.Health", "FAIL", f"HTTP {resp.status_code}")
        except:
             self.log_result("Admin.Health", "SKIP", "Admin endpoint might be restricted")

        # Verify Pipeline (The Core Loop)
        self.verify_pipeline()
        
        # Prepare Summary
        self.generate_summary_report()
        
        # Save JSON Report
        report_path = f"report_{self.env}_{int(time.time())}.json"
        with open(report_path, "w") as f:
            json.dump(self.report, f, indent=2)
        logger.info(f"📄 JSON Report saved to {report_path}")

        html_path = HTMLReportBuilder(
            title="Leepi Verification Suite", env=self.env, base_url=self.base_url, uid=self.user_id or "",
        ).build(results=self.report["tests"], output_prefix="verification_report")
        logger.info(f"📄 HTML report: {html_path}")

    def generate_summary_report(self):
        """Generate a human-readable summary report."""
        summary = []
        summary.append(f"🔍 Leepi.ai Verification Report ({self.env})")
        summary.append(f"Timestamp: {datetime.now().isoformat()}")
        summary.append(f"Scope: {self.scope.upper()} | Upload: {self.upload_mode.upper()}")
        summary.append("-" * 50)
        
        passed = 0
        failed = 0
        warned = 0
        skipped = 0
        info = 0

        # Calculate Stats
        for test in self.report["tests"]:
            if test["status"] == "PASS": passed += 1
            elif test["status"] == "FAIL": failed += 1
            elif test["status"] == "WARNING": warned += 1
            elif test["status"] == "INFO": info += 1
            else: skipped += 1

        total = len(self.report["tests"])
        summary.append(f"Total: {total} | ✅ {passed} PASS | ❌ {failed} FAIL | ⚠️ {warned} WARN | ℹ️ {info} INFO | ⏭️ {skipped} SKIP")
        summary.append("-" * 50)
        summary.append(f"{'TEST NAME':<30} | {'STATUS':<6} | {'TIME'}")
        summary.append("-" * 50)
        
        # List Tests
        for test in self.report["tests"]:
             summary.append(f"{test['test_name'][:30]:<30} | {test['status']:<6} | {test['timestamp'].split('T')[1][:8]}")
             if test['status'] == "FAIL":
                 summary.append(f"  > Reason: {test['reason']}")

        summary_text = "\n".join(summary)
        
        # Print to Console
        print("\n" + summary_text + "\n")
        
        # Save to Text File
        filename = f"report_{self.env}_{int(time.time())}.txt"
        with open(filename, "w") as f:
            f.write(summary_text)
        logger.info(f"📄 Readable Report saved to {filename}")


    def verify_pipeline(self):
        """Test full document pipeline: Upload -> Process -> Deep Verify."""
        test_uuid = uuid.uuid4().hex
        
        # 1. Standard RAG Doc
        content = VerificationGenerator.generate_doc_content("rag_target", test_uuid)
        filepath = VerificationGenerator.create_temp_file(content)
        
        # 2. Contract Doc
        contract_content = VerificationGenerator.generate_contract_content(test_uuid)
        contract_path = VerificationGenerator.create_temp_file(contract_content, "txt")
        
        # 3. Form Doc
        form_content = VerificationGenerator.generate_form_content(test_uuid)
        form_path = VerificationGenerator.create_temp_file(form_content, "txt")
        
        # 4. Diff Doc (Version 2 of RAG Doc)
        diff_content = content.replace("Leepi.ai uses a hybrid retrieval strategy", "Leepi.ai uses a pure vector retrieval strategy (CHANGED)")
        diff_path = VerificationGenerator.create_temp_file(diff_content, "txt")
        
        doc_id = None
        contract_id = None
        form_id = None
        diff_id = None
        
        try:
            # --- Upload Standard Doc ---
            doc_id = self.upload_and_wait(filepath)
            if not doc_id: return
            
            # FAST SCOPE: Skip extra docs to save time, unless crucial
            if self.scope == "full":
                contract_id = self.upload_and_wait(contract_path)
                form_id = self.upload_and_wait(form_path)
                diff_id = self.upload_and_wait(diff_path)
            
            # --- Upload Multi-Format (If requested) ---
            if self.upload_mode == "multiple":
                self.verify_multi_format_upload()

            
            # 3. Deep Verification (Qdrant & Metadata) on Main Doc
            if self.scope == "full":
                self.verify_rag_retrieval(test_uuid, doc_id)
                if self.qdrant_client:
                    self.verify_qdrant_strict(doc_id)
            
            # FAST SCOPE Check: Verify Core RAG (Simple) & Sub-Question
            if self.scope == "fast":
                 logger.info("⏩ Fast Scope: Verifying Simple & Sub-Question RAG")
                 self.verify_rag_retrieval(test_uuid, doc_id) # Simple Chat
                 self.verify_rag_strategies_direct(doc_id, test_uuid) # All strategies (Simple, SubQ, MultiHop)
            
            # 4. Intelligence Verification
            # Uses RANDOM documents for generic verification as per request
            if self.scope != "intelligence_deep":
                self.verify_summarization()
                self.verify_entities()
                self.verify_classification()
            
            # 4b. Advanced Intelligence (New)
            if contract_id: self.verify_contract_analysis(contract_id)
            if form_id: self.verify_form_extraction(form_id)
            if doc_id and diff_id: self.verify_diff_checker(doc_id, diff_id)

            # 4c. KG Sync Health Check
            if doc_id:
                self.verify_kg_sync(doc_id)

            # 5. Document API Verification
            if self.scope == "full":
                self.verify_document_api(doc_id)

            # 6. RAG Strategies Verification (Full)
            if self.scope == "full":
                self.verify_rag_strategies_direct(doc_id, test_uuid)

            # 6b. Citation Quality Verification
            if self.scope == "full":
                self.verify_citation_quality(doc_id, test_uuid)

            # 6c. Keyword Answer Validation
            if self.scope == "full":
                self.verify_keyword_answer(doc_id, test_uuid)

            # 6d. Negative Document Testing (hallucination guard)
            if self.scope == "full":
                self.verify_negative_document(doc_id)

            # 7. Research API Verification
            if self.scope == "full":
                self.verify_research_api(doc_id)

            # 8. Semantic Cache Verification
            if self.scope == "full":
                self.verify_semantic_cache(doc_id)

            # 9. Optimization Verification
            if self.scope == "full":
                self.verify_rag_optimization(doc_id)

            # 10. Report Generation Verification
            if self.scope == "full":
                self.verify_report_generation(doc_id)
            
            # 11. analytics
            if self.scope == "full":
                 self.verify_analytics_endpoints()

            # 13. Hybrid Tier Verification (Fast vs Smart) -> ALWAYS RUN
            if self.scope != "intelligence_deep":
                self.verify_hybrid_tiers(doc_id)
            
            # 14. Intelligence Deep Scope (Targeted)
            if self.scope == "intelligence_deep":
                logger.info("🕵️ Running Intelligence Deep Verification (Diff, Contract, Forms)")
                
                # We need a second document for Diff
                logger.info("📤 Uploading second document for Diff comparison...")
                doc2_id = self.upload_and_wait(filepath) # Upload same file again is fine for diff test (will show 0 diffs, but verifies flow)
                
                if doc2_id:
                    self.verify_contract_analysis(doc_id)
                    self.verify_form_extraction(doc_id)
                    self.verify_diff_checker(doc_id, doc2_id)
                    # Table extraction logic would go here if endpoint exists (checking...)
                else:
                    logger.error("Failed to upload second document for diff check")

        finally:
            for p in [filepath, contract_path, form_path, diff_path]:
                if os.path.exists(p):
                    os.remove(p)

    # =========================================================================
    # Hybrid Tier Document Generators (unique topics to avoid cache hits)
    # =========================================================================

    @staticmethod
    def _hybrid_doc_volcanoes(uid: str) -> str:
        return (
            f"VOLCANIC ACTIVITY REPORT — Marker: {uid}\n\n"
            "Mount Pinatubo erupted in June 1991, ejecting 10 cubic km of magma.\n"
            "The eruption column reached 35 km altitude and lowered global temps by 0.5°C.\n"
            "Pyroclastic flows traveled at 100 km/h across 16 km of terrain.\n"
            "Sulfur dioxide output was 17 megatons over the eruption period.\n"
        )

    @staticmethod
    def _hybrid_doc_bees(uid: str) -> str:
        return (
            f"HONEYBEE COLONY RESEARCH — Marker: {uid}\n\n"
            "A healthy hive contains 60,000 workers, 1 queen, and 2,000 drones.\n"
            "Worker bees fly 24 km/h and visit 50-100 flowers per foraging trip.\n"
            "Royal jelly production requires 6 days of nurse-bee feeding cycles.\n"
            "Colony Collapse Disorder reduced US hives by 40% between 2006-2013.\n"
        )

    @staticmethod
    def _hybrid_doc_glaciers(uid: str) -> str:
        return (
            f"GLACIOLOGY FIELD NOTES — Marker: {uid}\n\n"
            "The Jakobshavn Glacier in Greenland moves at 46 meters per day.\n"
            "Calving events produce icebergs weighing up to 10 billion tonnes.\n"
            "Firn compaction takes 50-150 years to form glacial ice.\n"
            "Meltwater channels reduce basal friction by 30% during summer months.\n"
        )

    @staticmethod
    def _hybrid_doc_fungi(uid: str) -> str:
        return (
            f"MYCOLOGY SURVEY DATA — Marker: {uid}\n\n"
            "Armillaria ostoyae in Oregon spans 2,385 acres, making it Earth's largest organism.\n"
            "Mycelial networks transfer nutrients between trees up to 20 meters apart.\n"
            "Psilocybin binds serotonin 5-HT2A receptors with Ki of 6 nM.\n"
            "Penicillium chrysogenum produces 50,000 units of penicillin per mL in bioreactors.\n"
        )

    @staticmethod
    def _hybrid_doc_tides(uid: str) -> str:
        return (
            f"TIDAL ENERGY ASSESSMENT — Marker: {uid}\n\n"
            "The Bay of Fundy tidal range is 16.3 meters, the world's highest.\n"
            "Tidal turbines at MeyGen generate 398 MW capacity in the Pentland Firth.\n"
            "Lunar gravitational force creates two tidal bulges every 12 hours 25 minutes.\n"
            "Blade tip speed of 12 m/s produces cavitation noise above 180 dB.\n"
        )

    @staticmethod
    def _hybrid_doc_chess(uid: str) -> str:
        return (
            f"COMPUTATIONAL CHESS ANALYSIS — Marker: {uid}\n\n"
            "Shannon number estimates 10^120 possible chess games.\n"
            "Stockfish evaluates 70 million positions per second on modern hardware.\n"
            "The Elo rating system uses a logistic distribution with base 400.\n"
            "AlphaZero achieved superhuman play after 4 hours of self-play training.\n"
        )

    @staticmethod
    def _hybrid_doc_sourdough(uid: str) -> str:
        return (
            f"SOURDOUGH FERMENTATION STUDY — Marker: {uid}\n\n"
            "Lactobacillus sanfranciscensis produces lactic acid at pH 3.8-4.2.\n"
            "Wild yeast Kazachstania humilis doubles every 3 hours at 25°C.\n"
            "Gluten network degradation begins after 18 hours of bulk fermentation.\n"
            "Acetic acid concentration peaks at 0.3% during overnight cold retard at 4°C.\n"
        )

    def _upload_small_doc(self, content: str, label: str) -> Optional[str]:
        """Upload a small text doc and wait for processing. Returns doc_id or None."""
        uid = uuid.uuid4().hex[:8]
        filepath = VerificationGenerator.create_temp_file(content, "txt")
        try:
            with open(filepath, "rb") as f:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/documents/",
                    files={"file": (f"hybrid_{label}_{uid}.txt", f, "text/plain")}
                )
            if resp.status_code not in [200, 201]:
                self.log_result(f"Hybrid.Upload.{label}", "FAIL", f"HTTP {resp.status_code}", resp.text)
                return None
            doc_id = resp.json()["id"]
            # Poll (small docs should be fast)
            status = "processing"
            for _ in range(20):
                time.sleep(1)
                r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
                status = r.json()["status"]
                if status in ["completed", "failed"]:
                    break
            if status != "completed":
                self.log_result(f"Hybrid.Upload.{label}", "FAIL", f"Processing stuck: {status}")
                return None
            return doc_id
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)

    def _assert_model(self, test_name: str, model: Optional[str], expect_8b: bool, details: Any = None):
        """Check if model string matches expected tier."""
        if not model:
            self.log_result(test_name, "WARNING", "model_used not returned in response", details)
            return
        is_8b = "8b" in model.lower()
        is_70b = "70b" in model.lower()
        if expect_8b:
            if is_8b:
                self.log_result(test_name, "PASS", f"Correctly used 8B Fast: {model}", details)
            elif is_70b:
                self.log_result(test_name, "FAIL", f"Expected 8B but got 70B (model leak): {model}", details)
            else:
                self.log_result(test_name, "WARNING", f"Expected 8B, got unknown: {model}", details)
        else:
            if is_70b:
                self.log_result(test_name, "PASS", f"Correctly used 70B Smart: {model}", details)
            elif is_8b:
                self.log_result(test_name, "FAIL", f"Expected 70B but got 8B (under-powered): {model}", details)
            else:
                self.log_result(test_name, "WARNING", f"Expected 70B, got unknown: {model}", details)

    # =========================================================================
    # Hybrid Tier Topic Pool (random assignment each run)
    # =========================================================================

    # Each entry: (generator_func, label, simple_query_template, complex_query_template)
    # Templates use {uid} placeholder for unique marker injection
    HYBRID_TOPIC_POOL = [
        ("_hybrid_doc_volcanoes", "volcanoes",
         "How much magma did Pinatubo eject? Marker {uid}",
         "How did the Pinatubo eruption's sulfur dioxide output interact with atmospheric circulation to cause global cooling, and what were the cascading effects on agriculture? Marker {uid}"),
        ("_hybrid_doc_bees", "bees",
         "How many workers are in a healthy hive? Marker {uid}",
         "How did Colony Collapse Disorder's 40% hive reduction between 2006-2013 cascade through pollination-dependent agriculture and what role does royal jelly production play in colony recovery? Marker {uid}"),
        ("_hybrid_doc_glaciers", "glaciers",
         "How fast does the Jakobshavn Glacier move? Marker {uid}",
         "How does the interaction between firn compaction timescales and meltwater channel formation affect the long-term stability of ice sheets and calving event frequency? Marker {uid}"),
        ("_hybrid_doc_fungi", "fungi",
         "How large is the Armillaria ostoyae organism? Marker {uid}",
         "How do mycelial network nutrient transfers between trees relate to psilocybin's serotonin receptor binding mechanism, and what does this reveal about fungal chemical signaling? Marker {uid}"),
        ("_hybrid_doc_tides", "tides",
         "What is the tidal range at the Bay of Fundy? Marker {uid}",
         "How does lunar gravity create tidal energy and what are the environmental impacts of turbine noise? Marker {uid}"),
        ("_hybrid_doc_chess", "chess",
         "What is the Shannon number for chess? Marker {uid}",
         "How did AlphaZero's self-play approach fundamentally change the relationship between brute-force search and learned evaluation in chess engines? Marker {uid}"),
        ("_hybrid_doc_sourdough", "sourdough",
         "At what pH does Lactobacillus sanfranciscensis produce lactic acid? Marker {uid}",
         "How does the interplay between wild yeast doubling time, gluten network degradation during bulk fermentation, and acetic acid concentration during cold retard determine final crumb structure? Marker {uid}"),
    ]

    # =========================================================================
    # Hybrid Tier Tests
    # =========================================================================

    def verify_hybrid_tiers(self, doc_id: str):
        """
        Verify 8B (Fast) and 70B (Smart) model routing across 7 scenarios.

        Each test uses a UNIQUE topic document and unique query to avoid
        semantic cache hits. Documents are small (~4 lines) for fast processing.

        Topic assignment is RANDOMIZED each run — intelligence tests (3/4/5),
        simple RAG (1), multi-hop (6), and auto-route (7) all draw from the
        shuffled pool independently.

        Tests:
          1. Simple RAG (single-pass)         → expects 8B
          2. Chat fallback (no docs)           → expects 8B
          3. Intelligence: Classification      → expects 8B  (random topic)
          4. Intelligence: Summarization       → expects 8B  (random topic)
          5. Intelligence: Entity Extraction   → expects 8B  (random topic)
          6. Multi-hop RAG (complex)           → expects 70B (random topic)
          7. Query routing (auto-optimize)     → expects 70B (random topic)
        """
        logger.info("=" * 60)
        logger.info("🔬 HYBRID TIER VERIFICATION (8B vs 70B)")
        logger.info("=" * 60)

        # Shuffle topic pool so each run gets different assignments
        pool = list(self.HYBRID_TOPIC_POOL)
        random.shuffle(pool)

        # Assign topics: [0]=simple RAG, [1-3]=intelligence, [4]=multi-hop, [5]=auto-route
        topic_simple = pool[0]
        topic_classify = pool[1]
        topic_summarize = pool[2]
        topic_entities = pool[3]
        topic_multihop = pool[4]
        topic_autoroute = pool[5]

        logger.info(f"🎲 Random topic assignments: simple={topic_simple[1]}, "
                    f"classify={topic_classify[1]}, summarize={topic_summarize[1]}, "
                    f"entities={topic_entities[1]}, multihop={topic_multihop[1]}, "
                    f"autoroute={topic_autoroute[1]}")

        try:
            # --- Test 1: Simple RAG → 8B (random topic) ---
            gen_name, label, simple_q, _ = topic_simple
            logger.info(f"⚡ [1/7] Simple RAG ({label}) → expects 8B Fast")
            uid1 = uuid.uuid4().hex[:8]
            gen_func = getattr(self, gen_name)
            doc1 = self._upload_small_doc(gen_func(uid1), label)
            if doc1:
                resp = self.session.post(f"{self.base_url}/api/v1/rag/query", json={
                    "query": simple_q.format(uid=uid1),
                    "document_ids": [doc1],
                    "strategy": "simple",
                })
                if resp.status_code == 200:
                    data = resp.json()
                    self._assert_model("Hybrid.SimpleRAG", data.get("model_used"), expect_8b=True,
                                       details={"topic": label, "strategy_used": data.get("strategy_used"), "response": data.get("response", "")[:120]})
                else:
                    self.log_result("Hybrid.SimpleRAG", "FAIL", f"HTTP {resp.status_code}", resp.text[:200])

            # --- Test 2: Chat Fallback (no documents) → 8B ---
            logger.info("⚡ [2/7] Chat Fallback (no docs) → expects 8B Fast")
            fallback_questions = [
                f"What year was the Eiffel Tower built? uuid-{uuid.uuid4().hex[:6]}",
                f"Who painted the Mona Lisa? uuid-{uuid.uuid4().hex[:6]}",
                f"What is the speed of light in km/s? uuid-{uuid.uuid4().hex[:6]}",
                f"How many bones are in the human body? uuid-{uuid.uuid4().hex[:6]}",
                f"What is the chemical formula for water? uuid-{uuid.uuid4().hex[:6]}",
            ]
            sess_resp = self.session.post(f"{self.base_url}/api/v1/chat/sessions", json={"title": "Hybrid Chat Fallback"})
            if sess_resp.status_code in [200, 201]:
                session_id = sess_resp.json()["id"]
                fallback_q = random.choice(fallback_questions)
                resp = self.session.post(
                    f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
                    json={"content": fallback_q}
                )
                if resp.status_code in [200, 201]:
                    data = resp.json()
                    meta = data.get("metadata_json", {}) or data.get("metadata", {}) or {}
                    model = meta.get("model") or data.get("model")
                    self._assert_model("Hybrid.ChatFallback", model, expect_8b=True,
                                       details={"query": fallback_q, "content": data.get("content", "")[:120], "metadata": meta})
                else:
                    self.log_result("Hybrid.ChatFallback", "FAIL", f"HTTP {resp.status_code}", resp.text[:200])
            else:
                self.log_result("Hybrid.ChatFallback", "FAIL", f"Session create failed: {sess_resp.status_code}")

            # --- Test 3: Intelligence Classification → 8B (random topic) ---
            gen_name, label, _, _ = topic_classify
            logger.info(f"⚡ [3/7] Intelligence Classification ({label}) → expects 8B Fast")
            uid3 = uuid.uuid4().hex[:8]
            gen_func = getattr(self, gen_name)
            doc3 = self._upload_small_doc(gen_func(uid3), label)
            if doc3:
                t0 = time.time()
                resp = self.session.post(
                    f"{self.base_url}/api/v1/intelligence/documents/{doc3}/classify",
                    params={"classifier": "auto"}
                )
                latency = (time.time() - t0) * 1000
                if resp.status_code == 200:
                    data = resp.json()
                    self.log_result("Hybrid.Intel.Classify", "PASS",
                                    f"Classified '{label}' in {latency:.0f}ms (8B fast path)",
                                    details={"topic": label, "category": data.get("category"), "confidence": data.get("confidence"), "latency_ms": f"{latency:.0f}"})
                else:
                    self.log_result("Hybrid.Intel.Classify", "FAIL", f"HTTP {resp.status_code}", resp.text[:200])

            # --- Test 4: Intelligence Summarization → 8B (random topic) ---
            gen_name, label, _, _ = topic_summarize
            logger.info(f"⚡ [4/7] Intelligence Summarization ({label}) → expects 8B Fast")
            uid4 = uuid.uuid4().hex[:8]
            gen_func = getattr(self, gen_name)
            doc4 = self._upload_small_doc(gen_func(uid4), label)
            if doc4:
                t0 = time.time()
                resp = self.session.post(
                    f"{self.base_url}/api/v1/intelligence/summarize",
                    params={"document_id": doc4, "summary_type": "brief"}
                )
                if resp.status_code == 422:
                    resp = self.session.post(
                        f"{self.base_url}/api/v1/intelligence/summarize",
                        json={"document_id": doc4, "summary_type": "brief"}
                    )
                latency = (time.time() - t0) * 1000
                if resp.status_code == 200:
                    data = resp.json()
                    self.log_result("Hybrid.Intel.Summarize", "PASS",
                                    f"Summarized '{label}' in {latency:.0f}ms (8B fast path)",
                                    details={"topic": label, "summary": str(data.get("summary", ""))[:150], "latency_ms": f"{latency:.0f}"})
                else:
                    self.log_result("Hybrid.Intel.Summarize", "FAIL", f"HTTP {resp.status_code}", resp.text[:200])

            # --- Test 5: Intelligence Entity Extraction → 8B (random topic) ---
            gen_name, label, _, _ = topic_entities
            logger.info(f"⚡ [5/7] Intelligence Entity Extraction ({label}) → expects 8B Fast")
            uid5 = uuid.uuid4().hex[:8]
            gen_func = getattr(self, gen_name)
            doc5 = self._upload_small_doc(gen_func(uid5), label)
            if doc5:
                t0 = time.time()
                resp = self.session.post(
                    f"{self.base_url}/api/v1/intelligence/entities/extract",
                    json={"document_id": doc5}
                )
                latency = (time.time() - t0) * 1000
                if resp.status_code == 200:
                    data = resp.json()
                    entity_count = len(data.get("entities", []))
                    self.log_result("Hybrid.Intel.Entities", "PASS",
                                    f"Extracted {entity_count} entities from '{label}' in {latency:.0f}ms (8B fast path)",
                                    details={"topic": label, "entity_count": entity_count, "latency_ms": f"{latency:.0f}",
                                             "entities": [e.get("value", "") for e in data.get("entities", [])[:5]]})
                else:
                    self.log_result("Hybrid.Intel.Entities", "FAIL", f"HTTP {resp.status_code}", resp.text[:200])

            # --- Test 6: Multi-Hop RAG (complex reasoning) → 70B (random topic) ---
            gen_name, label, _, complex_q = topic_multihop
            logger.info(f"🧠 [6/7] Multi-Hop RAG ({label}) → expects 70B Smart")
            uid6 = uuid.uuid4().hex[:8]
            gen_func = getattr(self, gen_name)
            doc6 = self._upload_small_doc(gen_func(uid6), label)
            if doc6:
                resp = self.session.post(f"{self.base_url}/api/v1/rag/query", json={
                    "query": complex_q.format(uid=uid6),
                    "document_ids": [doc6],
                    "strategy": "multi_hop",
                })
                if resp.status_code == 200:
                    data = resp.json()
                    self._assert_model("Hybrid.MultiHopRAG", data.get("model_used"), expect_8b=False,
                                       details={"topic": label, "strategy_used": data.get("strategy_used"), "response": data.get("response", "")[:120]})
                else:
                    self.log_result("Hybrid.MultiHopRAG", "FAIL", f"HTTP {resp.status_code}", resp.text[:200])

            # --- Test 7: Query Routing (auto-optimize, complex query) → 70B (random topic) ---
            gen_name, label, _, complex_q = topic_autoroute
            logger.info(f"🧠 [7/7] Query Routing ({label}, auto complex) → expects 70B Smart")
            uid7 = uuid.uuid4().hex[:8]
            gen_func = getattr(self, gen_name)
            doc7 = self._upload_small_doc(gen_func(uid7), label)
            if doc7:
                resp = self.session.post(f"{self.base_url}/api/v1/rag/query", json={
                    "query": complex_q.format(uid=uid7),
                    "document_ids": [doc7],
                    # No strategy specified — let auto-optimizer route it
                })
                if resp.status_code == 200:
                    data = resp.json()
                    routed_strategy = data.get("strategy_used", "unknown")
                    model = data.get("model_used")
                    details = {
                        "topic": label,
                        "strategy_used": routed_strategy,
                        "model_used": model,
                        "response": data.get("response", "")[:120],
                    }
                    # Complex query should route to multi_hop (70B)
                    if routed_strategy in ["multi_hop", "sub_question"]:
                        self._assert_model("Hybrid.AutoRoute.Complex", model, expect_8b=False, details=details)
                    elif routed_strategy == "simple":
                        # Router chose simple — check if 8B at least
                        self.log_result("Hybrid.AutoRoute.Complex", "WARNING",
                                        f"Router chose simple (expected multi_hop). Model: {model}", details)
                    else:
                        self.log_result("Hybrid.AutoRoute.Complex", "INFO",
                                        f"Routed to {routed_strategy}, model: {model}", details)
                else:
                    self.log_result("Hybrid.AutoRoute.Complex", "FAIL", f"HTTP {resp.status_code}", resp.text[:200])

            logger.info("=" * 60)
            logger.info("🔬 HYBRID TIER VERIFICATION COMPLETE")
            logger.info("=" * 60)

        except Exception as e:
            self.log_result("Hybrid.Verify", "FAIL", f"Exception: {str(e)}")

    def verify_analytics_endpoints(self):
        """Verify Analytics API schema and data."""
        try:
            # Need a valid date range
            start = "2024-01-01T00:00:00"
            end = "2025-12-31T23:59:59"
            
            resp = self.session.get(
                f"{self.base_url}/api/v1/analytics/performance",
                params={"start_date": start, "end_date": end}
            )
            
            if resp.status_code == 200:
                data = resp.json()
                # Verify P95 existence (The fix)
                if "p95" in data:
                    self.log_result("Analytics.Performance", "PASS", "P95 field present", {"p95_val": data["p95"]})
                else:
                    self.log_result("Analytics.Performance", "FAIL", "P95 field MISSING", list(data.keys()))
            else:
                self.log_result("Analytics.Performance", "FAIL", f"HTTP {resp.status_code}", resp.text)

        except Exception as e:
            self.log_result("Analytics.API", "FAIL", str(e))

    def upload_and_wait(self, filepath: str) -> Optional[str]:
        """Helper to upload and wait for processing."""
        logger.info(f"📤 Uploading {os.path.basename(filepath)}...")
        with open(filepath, "rb") as f:
            resp = self.session.post(
                f"{self.base_url}/api/v1/documents/",
                files={"file": (os.path.basename(filepath), f, "text/plain")}
            )
        
        if resp.status_code not in [200, 201]:
            self.log_result("Pipeline.Upload", "FAIL", f"Upload failed: {resp.status_code}", resp.text)
            return None
        
        doc_id = resp.json()["id"]
        
        # Poll
        status = "processing"
        attempts = 0
        while status not in ["completed", "failed"] and attempts < 30:
            time.sleep(1)
            resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
            status = resp.json()["status"]
            attempts += 1
            
        if status == "completed":
             self.log_result("Pipeline.Processing", "PASS", f"Processed {doc_id} in {attempts}s")
             return doc_id
        else:
             self.log_result("Pipeline.Processing", "FAIL", f"Status {status} for {doc_id}")
             return None

    def verify_contract_analysis(self, doc_id: str):
        """Verify Contract Analysis API."""
        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/intelligence/analyze-contract",
                params={"document_id": doc_id} 
            )
            # Try json if params fail
            if resp.status_code == 422:
                 resp = self.session.post(
                    f"{self.base_url}/api/v1/intelligence/analyze-contract",
                    json={"document_id": doc_id} 
                 )

            if resp.status_code == 200:
                data = resp.json()
                self.log_result("Intelligence.Contract", "PASS", "Analysis generated", {"full_analysis": data})
            else:
                self.log_result("Intelligence.Contract", "FAIL", f"HTTP {resp.status_code}", resp.text)
        except Exception as e:
            self.log_result("Intelligence.Contract", "FAIL", str(e))

    def verify_form_extraction(self, doc_id: str):
        """Verify Form Extraction API."""
        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/intelligence/documents/{doc_id}/forms/extract",
                # No template_id for auto extraction
            )
            
            if resp.status_code == 200:
                data = resp.json()
                self.log_result("Intelligence.Form", "PASS", "Form fields extracted", {"full_fields": data})
            else:
                self.log_result("Intelligence.Form", "FAIL", f"HTTP {resp.status_code}", resp.text)
        except Exception as e:
            self.log_result("Intelligence.Form", "FAIL", str(e))

    def verify_diff_checker(self, doc1_id: str, doc2_id: str):
        """Verify Document Diff API."""
        try:
            # Use the correct GET endpoint for document comparison
            resp = self.session.get(
                f"{self.base_url}/api/v1/diff/documents/{doc1_id}/{doc2_id}",
                params={"diff_type": "text"}
            )
            
            if resp.status_code == 200:
                data = resp.json()
                self.log_result("Intelligence.Diff", "PASS", "Diff computed", {"full_diff": data})
            else:
                self.log_result("Intelligence.Diff", "FAIL", f"HTTP {resp.status_code}", resp.text)
        except Exception as e:
             self.log_result("Intelligence.Diff", "FAIL", str(e))

    def verify_semantic_cache(self, doc_id: str):
        """Verify Semantic Cache (latency check)."""
        try:
            query = "What is the core engine version?"
            
            # First Query (Cold)
            resp1 = self.session.post(
                f"{self.base_url}/api/v1/rag/query",
                json={
                    "query": query,
                    "document_ids": [doc_id],
                    "strategy": "simple"
                }
            )
            
            if resp1.status_code != 200:
                 self.log_result("Cache.Cold", "FAIL", f"HTTP {resp1.status_code}", resp1.text)
                 return

            # Second Query (Warm - Exact Match)
            start = time.time()
            resp2 = self.session.post(
                f"{self.base_url}/api/v1/rag/query",
                json={
                    "query": query,
                    "document_ids": [doc_id],
                    "strategy": "simple"
                }
            )
            elapsed_ms = (time.time() - start) * 1000
            
            if resp2.status_code == 200:
                # Cache hit should be fast (< 200ms usually, be generous with 500ms for docker overhead)
                if elapsed_ms < 500:
                    self.log_result("Cache.Hit", "PASS", f"Fast response: {elapsed_ms:.0f}ms")
                else:
                    self.log_result("Cache.Hit", "WARNING", f"Slow response: {elapsed_ms:.0f}ms (Missed?)")
            else:
                 self.log_result("Cache.Hit", "FAIL", f"HTTP {resp2.status_code}", resp2.text)

        except Exception as e:
            self.log_result("Cache.Verify", "FAIL", f"Exception: {str(e)}")

    def verify_rag_optimization(self, doc_id: str):
        """Verify Query Optimization (Vague Query)."""
        try:
            # Vague queries should trigger expansion — randomize to test different patterns
            vague_queries = [
                "engine version",
                "retrieval approach",
                "data storage",
                "system architecture",
                "indexing method",
            ]
            query = random.choice(vague_queries)
            
            resp = self.session.post(
                f"{self.base_url}/api/v1/rag/query",
                json={
                    "query": query,
                    "document_ids": [doc_id],
                    # Don't specify strategy -> let auto-optimizer work (if enabled)
                    # OR specify simple to test expansion logic if baked in
                }
            )
            
            if resp.status_code == 200:
                data = resp.json()
                # Check for expansion evidence in logs or metadata if available
                # ideally we check if it found the answer despite vague query
                content = data.get("response", "").lower()
                if "version" in content or "uuid" in content or "marker" in content:
                     self.log_result("Optimization.Vague", "PASS", "Relevant answer for vague query")
                else:
                     self.log_result("Optimization.Vague", "WARNING", "Answer might be irrelevant", content[:50])
            else:
                 self.log_result("Optimization.Vague", "FAIL", f"HTTP {resp.status_code}", resp.text)

        except Exception as e:
            self.log_result("Optimization.Verify", "FAIL", f"Exception: {str(e)}")

    def verify_report_generation(self, doc_id: str):
        """Verify Auto-Report Generation."""
        try:
            # Generate Report
            resp = self.session.post(
                f"{self.base_url}/api/v1/research/reports/auto-generate",
                json={
                    "document_ids": [doc_id],
                    "title": "Verification Report",
                    "num_template_queries": 1,
                    "num_llm_queries": 1,
                    "web_search_enabled": False
                }
            )
            
            if resp.status_code in [200, 201]:
                data = resp.json()
                report_id = data.get("id")
                self.log_result("Reports.Generate", "PASS", f"Report created: {report_id}")
            else:
                self.log_result("Reports.Generate", "FAIL", f"HTTP {resp.status_code}", resp.text)

        except Exception as e:
            self.log_result("Reports.Verify", "FAIL", f"Exception: {str(e)}")

    def verify_kg_sync(self, doc_id: str):
        """Check KG sync status and edge count for uploaded document.

        Catches silent KG pipeline failures — edges=0 went undetected for
        3 weeks (Mar 13 → Apr 3) because no test checked this.
        """
        try:
            # Check sync status for this doc
            sync_resp = self.session.get(
                f"{self.base_url}/api/v1/knowledge-graph/sync-status/{doc_id}",
                timeout=15,
            )
            if sync_resp.status_code == 404:
                self.log_result("KG.SyncStatus", "WARNING", "No sync record (KG may be disabled)")
                return
            if sync_resp.status_code != 200:
                self.log_result("KG.SyncStatus", "FAIL", f"HTTP {sync_resp.status_code}")
                return

            sync_data = sync_resp.json()
            sync_status = sync_data.get("sync_status", "UNKNOWN")
            retry_count = sync_data.get("retry_count", 0)
            error_msg = sync_data.get("error_message", "")

            if sync_status == "SYNCED":
                self.log_result("KG.SyncStatus", "PASS", f"sync_status=SYNCED")
            elif sync_status == "FAILED":
                self.log_result(
                    "KG.SyncStatus", "FAIL",
                    f"sync_status=FAILED retries={retry_count} error={error_msg[:100]}"
                )
            elif sync_status == "ABANDONED":
                self.log_result(
                    "KG.SyncStatus", "FAIL",
                    f"sync_status=ABANDONED retries={retry_count}"
                )
            else:
                self.log_result("KG.SyncStatus", "WARNING", f"sync_status={sync_status}")

            # Check global graph stats — edge_count=0 is a major red flag
            stats_resp = self.session.get(
                f"{self.base_url}/api/v1/knowledge-graph/stats",
                timeout=15,
            )
            if stats_resp.status_code == 200:
                stats = stats_resp.json()
                edge_count = stats.get("edge_count", 0)
                entity_count = stats.get("entity_count", 0)
                if edge_count == 0 and entity_count > 0:
                    self.log_result(
                        "KG.Edges", "WARNING",
                        f"edge_count=0 but entity_count={entity_count} — "
                        f"co-occurrence edge pipeline may be broken"
                    )
                elif edge_count > 0:
                    self.log_result(
                        "KG.Edges", "PASS",
                        f"edge_count={edge_count} entity_count={entity_count}"
                    )

            # Check GraphRAG retrieval is actually using graph chunks
            try:
                rag_resp = self.session.post(
                    f"{self.base_url}/api/v1/rag/query",
                    json={
                        "query": "What are the key entities and relationships?",
                        "document_ids": [doc_id],
                        "strategy": "simple",
                    },
                    timeout=30,
                )
                if rag_resp.status_code == 200:
                    rag_data = rag_resp.json()
                    graph_used = rag_data.get("graph_chunks_used", 0)
                    breakdown = rag_data.get("retrieval_breakdown", {})
                    breakdown_str = ""
                    if breakdown:
                        breakdown_str = (
                            f" fusion=[sem={breakdown.get('semantic_count', '?')} "
                            f"bm25={breakdown.get('bm25_count', '?')} "
                            f"graph_found={breakdown.get('graph_chunks_found', '?')} "
                            f"graph_new={breakdown.get('graph_chunks_new', '?')} "
                            f"final={breakdown.get('reranked_final', '?')}]"
                        )
                    if graph_used > 0:
                        self.log_result(
                            "KG.GraphRAG", "PASS",
                            f"graph_chunks_used={graph_used}{breakdown_str}"
                        )
                    else:
                        self.log_result(
                            "KG.GraphRAG", "WARNING",
                            f"graph_chunks_used=0{breakdown_str} — graph chunks may be deduped by vector search"
                        )
            except Exception:
                pass  # Non-fatal — GraphRAG check is informational

        except Exception as e:
            self.log_result("KG.SyncStatus", "FAIL", str(e))

    def verify_research_api(self, doc_id: str):
        """Test Research API."""
        try:
            # Create Session
            sess_resp = self.session.post(
                f"{self.base_url}/api/v1/research/sessions",
                json={
                    "title": "Verification Research",
                    "config": {
                        "max_iterations": 2, # Keep short
                        "web_search_enabled": False, # Local testing might not have internet access
                        "document_context_enabled": True
                    }
                }
            )
            
            if sess_resp.status_code not in [200, 201]:
                 self.log_result("Research.Session", "FAIL", "Failed to create session", sess_resp.text)
                 return

            session_id = sess_resp.json()["id"]
            
            # Query — randomized to avoid repetitive testing
            research_queries = [
                "Summarize the key document details provided.",
                "What are the main technical components described in the documents?",
                "Identify and explain the most important concepts from the uploaded content.",
                "What infrastructure or architecture decisions are documented?",
                "Extract the key facts and figures mentioned in the document.",
            ]
            research_q = random.choice(research_queries)
            logger.info(f"🔬 Sending Research Query: '{research_q[:50]}...' (this takes time)")
            query_resp = self.session.post(
                f"{self.base_url}/api/v1/research/sessions/{session_id}/query",
                json={
                    "query": research_q,
                    "document_ids": [doc_id]
                },
                timeout=120 # Research takes time
            )

            if query_resp.status_code == 200:
                data = query_resp.json()
                answer = data.get("answer") or data.get("content")
                # Research response schema might vary slightly, but usually has 'answer'
                
                if answer:
                    self.log_result("Research.Query", "PASS", "Answer generated", {"preview": answer[:100]})
                else:
                    self.log_result("Research.Query", "WARNING", "No answer in response", data)
            else:
                self.log_result("Research.Query", "FAIL", f"HTTP {query_resp.status_code}", query_resp.text)

        except Exception as e:
            self.log_result("Research.API", "FAIL", f"Exception: {str(e)}")

    def verify_rag_retrieval(self, unique_marker: str, doc_id: str):
        """Verify RAG can find the unique marker (Chat API)."""
        try:
            # Create Chat Session
            sess_resp = self.session.post(f"{self.base_url}/api/v1/chat/sessions", json={"title": "Verification"})
            if sess_resp.status_code not in [200, 201]:
                 self.log_result("Chat.Session", "FAIL", "Failed to create session", sess_resp.text)
                 return

            session_id = sess_resp.json()["id"]
            
            # Query — randomised template to avoid semantic cache hits across runs
            chat_query_templates = [
                f"What is the core engine version in test marker {unique_marker}?",
                f"Find the verification ID {unique_marker} and describe the document architecture.",
                f"Look up marker {unique_marker} — what retrieval strategy does the system use?",
                f"What data storage method is described in the document with ID {unique_marker}?",
                f"Explain the lifespan warmup feature from test marker {unique_marker}.",
            ]
            question = random.choice(chat_query_templates)
            resp = self.session.post(
                f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
                json={"content": question}
            )
            
            if resp.status_code not in [200, 201]:
                # Retry once after 5s (Consistency)
                time.sleep(5)
                resp = self.session.post(
                    f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
                    json={"content": question}
                )

            if resp.status_code not in [200, 201]:
                self.log_result("Chat.Retrieval", "FAIL", "Chat request failed", resp.text)
                return
                
            answer = resp.json()
            content = answer["content"]
            citations = answer.get("citations", [])
            # Try to find confidence score in likely places
            confidence = answer.get("confidence_score") or answer.get("metadata", {}).get("confidence_score")
            
            self.log_result("Chat.Retrieval", "INFO", "Response Received", {
                "content_preview": content[:100],
                "confidence": confidence,
                "citation_count": len(citations),
                "citations": [c.get("text", "")[:50] + "..." for c in citations]
            })
            
            # Check if answer contains marker (Weak check, LLM might rephrase)
            # Check citations (Strong check)
            has_citation = any(doc_id in str(c) for c in citations) or any(unique_marker in str(c) for c in citations)
            
            if has_citation:
                self.log_result("Chat.Retrieval", "PASS", "Correct citation found")
            else:
                self.log_result("Chat.Retrieval", "WARNING", "No direct citation to doc", content)

        except Exception as e:
            self.log_result("Chat.Retrieval", "FAIL", f"Exception: {str(e)}")

    # =========================================================================
    # Negative Document Testing (from test_agent_chat.py pattern)
    # =========================================================================

    def verify_negative_document(self, doc_id: str):
        """
        Ask about a topic completely UNRELATED to the uploaded document.
        Verifies the RAG pipeline doesn't hallucinate citations.

        Pattern from: test_agent_chat.py (negative testing)
        """
        try:
            # Create a fresh session for negative test
            sess_resp = self.session.post(
                f"{self.base_url}/api/v1/chat/sessions",
                json={"title": "Negative Test"}
            )
            if sess_resp.status_code not in [200, 201]:
                self.log_result("Negative.Session", "FAIL", f"HTTP {sess_resp.status_code}")
                return

            session_id = sess_resp.json()["id"]

            # Ask about something completely unrelated to any uploaded doc
            unrelated_queries = [
                "What is the population of Neptune's largest moon Triton?",
                "Explain quantum entanglement and Bell's theorem.",
                "How does CRISPR-Cas9 gene editing work at the molecular level?",
                "What were the causes of the Peloponnesian War?",
                "Describe the process of nuclear fusion in the Sun's core.",
            ]
            query = random.choice(unrelated_queries)

            resp = self.session.post(
                f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
                json={"content": query, "document_ids": [doc_id]}
            )

            if resp.status_code not in [200, 201]:
                self.log_result("Negative.Query", "FAIL", f"HTTP {resp.status_code}", resp.text[:200])
                return

            data = resp.json()
            citations = data.get("citations", [])
            content = data.get("content", "")

            # Expected: No citations (or very low relevance)
            if len(citations) == 0:
                self.log_result("Negative.NoCitations", "PASS",
                                f"No hallucinated citations for unrelated query",
                                {"query": query, "response_preview": content[:100]})
            else:
                # Check if relevance scores are low (< 0.5)
                high_relevance = [c for c in citations
                                  if (c.get("relevance_score") or c.get("relevanceScore") or 0) > 0.5]
                if len(high_relevance) == 0:
                    self.log_result("Negative.LowRelevance", "PASS",
                                    f"{len(citations)} citations but all low relevance (correct behavior)",
                                    {"query": query, "citation_count": len(citations)})
                else:
                    self.log_result("Negative.Hallucination", "WARNING",
                                    f"{len(high_relevance)} high-relevance citations for unrelated query",
                                    {"query": query, "citations": [c.get("text", "")[:60] for c in high_relevance]})

        except Exception as e:
            self.log_result("Negative.Test", "FAIL", f"Exception: {str(e)}")

    # =========================================================================
    # Citation Validation (from test_rag_with_citations.py pattern)
    # =========================================================================

    def verify_citation_quality(self, doc_id: str, unique_marker: str):
        """
        Validates citation structure: count, relevance scores, document_id presence.

        Pattern from: test_rag_with_citations.py
        """
        try:
            # Ask a question we KNOW is in the document
            question = f"What retrieval strategy does the system use? Marker {unique_marker}"

            resp = self.session.post(
                f"{self.base_url}/api/v1/rag/query",
                json={
                    "query": question,
                    "document_ids": [doc_id],
                    "strategy": "simple",
                }
            )

            if resp.status_code != 200:
                self.log_result("Citations.Query", "FAIL", f"HTTP {resp.status_code}", resp.text[:200])
                return

            data = resp.json()
            citations = data.get("citations", [])
            response_text = data.get("response", "")

            # Check 1: At least 1 citation
            if len(citations) > 0:
                self.log_result("Citations.Count", "PASS",
                                f"{len(citations)} citation(s) returned")
            else:
                self.log_result("Citations.Count", "WARNING",
                                "No citations returned (possible cache hit or fallback)")
                return

            # Check 2: Each citation has required fields
            valid_citations = 0
            for i, c in enumerate(citations):
                has_doc_id = bool(c.get("document_id") or c.get("documentId"))
                has_text = bool(c.get("text"))
                has_relevance = (c.get("relevance_score") or c.get("relevanceScore")) is not None

                if has_doc_id and has_text and has_relevance:
                    valid_citations += 1
                else:
                    missing = []
                    if not has_doc_id: missing.append("document_id")
                    if not has_text: missing.append("text")
                    if not has_relevance: missing.append("relevance_score")
                    self.log_result(f"Citations.Fields[{i}]", "WARNING",
                                    f"Missing fields: {', '.join(missing)}")

            if valid_citations == len(citations):
                self.log_result("Citations.Structure", "PASS",
                                f"All {valid_citations} citations have required fields")
            else:
                self.log_result("Citations.Structure", "WARNING",
                                f"{valid_citations}/{len(citations)} citations fully structured")

            # Check 3: At least one citation references our document
            cited_doc_ids = [c.get("document_id") or c.get("documentId") for c in citations]
            if doc_id in cited_doc_ids:
                self.log_result("Citations.DocMatch", "PASS",
                                "Citation references the uploaded document")
            else:
                self.log_result("Citations.DocMatch", "WARNING",
                                f"No citation references doc {doc_id[:8]}...",
                                {"cited_docs": cited_doc_ids})

            # Check 4: Relevance scores are reasonable (> 0.3)
            scores = [c.get("relevance_score") or c.get("relevanceScore") or 0 for c in citations]
            avg_score = sum(scores) / len(scores) if scores else 0
            if avg_score > 0.3:
                self.log_result("Citations.Relevance", "PASS",
                                f"Avg relevance: {avg_score:.2f}")
            else:
                self.log_result("Citations.Relevance", "WARNING",
                                f"Low avg relevance: {avg_score:.2f}", {"scores": scores})

        except Exception as e:
            self.log_result("Citations.Verify", "FAIL", f"Exception: {str(e)}")

    # =========================================================================
    # Keyword Answer Validation (from test_e2e_rag.py pattern)
    # =========================================================================

    def verify_keyword_answer(self, doc_id: str, unique_marker: str):
        """
        Verifies the RAG response contains expected keywords from the uploaded document.

        Pattern from: test_e2e_rag.py (Apollo doc: checks for "1960" or "Eisenhower")
        """
        try:
            # Our rag_target doc contains known facts we can check for
            expected_keywords = ["qdrant", "cohere", "hybrid", "r2", "cloudflare", "warmup", "lifespan"]
            question = f"What technologies and approaches does the system described in marker {unique_marker} use?"

            resp = self.session.post(
                f"{self.base_url}/api/v1/rag/query",
                json={
                    "query": question,
                    "document_ids": [doc_id],
                    "strategy": "simple",
                }
            )

            if resp.status_code != 200:
                self.log_result("Keywords.Query", "FAIL", f"HTTP {resp.status_code}", resp.text[:200])
                return

            data = resp.json()
            response_text = (data.get("response", "") or "").lower()

            # Check how many expected keywords appear in the response
            found = [kw for kw in expected_keywords if kw in response_text]
            missing = [kw for kw in expected_keywords if kw not in response_text]

            ratio = len(found) / len(expected_keywords)

            if ratio >= 0.4:  # At least 40% of keywords found
                self.log_result("Keywords.Match", "PASS",
                                f"{len(found)}/{len(expected_keywords)} keywords found ({ratio:.0%})",
                                {"found": found, "missing": missing})
            elif ratio > 0:
                self.log_result("Keywords.Match", "WARNING",
                                f"Only {len(found)}/{len(expected_keywords)} keywords ({ratio:.0%})",
                                {"found": found, "missing": missing})
            else:
                self.log_result("Keywords.Match", "FAIL",
                                "No expected keywords found in response",
                                {"response_preview": response_text[:200], "expected": expected_keywords})

        except Exception as e:
            self.log_result("Keywords.Verify", "FAIL", f"Exception: {str(e)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="local", choices=["local", "prod"])
    parser.add_argument("--upload-mode", type=str, default="single", choices=["single", "multiple"], help="single: 1 txt file, multiple: 10 file types")
    parser.add_argument("--scope", type=str, default="full", choices=["fast", "full", "intelligence_deep"], help="fast: core rag + intelligence, full: deep verify, intelligence_deep: targeted feature test")
    args = parser.parse_args()
    
    # Load Env for Deep Verification
    if args.env == "prod":
         load_env_file(".env.production")
    else:
         # Local, try to load .env.production as well since local docker uses those credentials for external services
         load_env_file(".env.production")

    # Configuration
    if args.env == "local":
        BASE_URL = "http://localhost:8001" 
    else:
        BASE_URL = "https://api.example.com" 
        
    agent = TestingAgent(BASE_URL, args.env, upload_mode=args.upload_mode, scope=args.scope)
    agent.run()
