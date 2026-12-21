#!/usr/bin/env python3
"""
Seed Test Data for Leepi.ai Local E2E Environment

Creates a test user and sample documents in the Docker-based test environment.

Usage:
    docker compose up -d
    python backend/scripts/seed_test_data.py
"""

import os
import sys
import requests
import time

# Configuration
API_URL = os.getenv("TEST_API_URL", "http://localhost:8001")
API_V1_URL = f"{API_URL}/api/v1"

TEST_EMAIL = "test@example.com"
TEST_PASSWORD = "CHANGE_ME"
TEST_FULL_NAME = "Harry Corp (E2E Test)"


def wait_for_backend(max_retries: int = 30) -> bool:
    """Wait for backend to be ready."""
    print(f"⏳ Waiting for backend at {API_URL}...")
    
    for i in range(max_retries):
        try:
            response = requests.get(f"{API_URL}/health", timeout=5)
            if response.status_code == 200:
                print("✅ Backend is ready!")
                return True
        except requests.exceptions.ConnectionError:
            pass
        
        print(f"   Attempt {i + 1}/{max_retries}...")
        time.sleep(2)
    
    print("❌ Backend did not become ready")
    return False


def create_test_user() -> dict:
    """Create or login the test user."""
    print(f"\n📝 Setting up test user: {TEST_EMAIL}")
    
    # Try to login first
    login_response = requests.post(
        f"{API_V1_URL}/auth/login",
        json={"email": TEST_EMAIL, "password": TEST_PASSWORD},
        timeout=30
    )
    
    if login_response.status_code == 200:
        print("✅ Test user already exists, logged in successfully")
        return login_response.json()
    
    # Register new user
    print("   User not found, registering...")
    register_response = requests.post(
        f"{API_V1_URL}/auth/register",
        json={
            "email": TEST_EMAIL,
            "password": TEST_PASSWORD,
            "full_name": TEST_FULL_NAME
        },
        timeout=30
    )
    
    if register_response.status_code not in [200, 201]:
        print(f"❌ Failed to register: {register_response.text}")
        sys.exit(1)
    
    print("✅ Test user registered")
    
    # Login with new user
    login_response = requests.post(
        f"{API_V1_URL}/auth/login",
        json={"email": TEST_EMAIL, "password": TEST_PASSWORD},
        timeout=30
    )
    
    if login_response.status_code != 200:
        print(f"❌ Failed to login after registration: {login_response.text}")
        sys.exit(1)
    
    return login_response.json()


def upload_sample_documents(token: str, user_id: str, org_id: str) -> list:
    """Upload sample documents for testing."""
    print("\n📄 Uploading sample documents...")
    
    headers = {
        "Authorization": f"Bearer {token}",
        "X-User-Id": user_id
    }
    if org_id:
        headers["X-Org-Id"] = org_id
    
    documents = []
    
    # Sample document 1: AI Guide
    doc1_content = """# Artificial Intelligence Guide

## What is AI?
Artificial Intelligence (AI) is the simulation of human intelligence in machines.

## Machine Learning
Machine Learning is a subset of AI that enables systems to learn from data.

### Types of ML:
1. Supervised Learning
2. Unsupervised Learning
3. Reinforcement Learning

## Deep Learning
Deep Learning uses neural networks with multiple layers for complex tasks.

## Natural Language Processing
NLP helps computers understand and process human language.

Keywords: AI, machine learning, deep learning, NLP, neural networks
"""

    # Sample document 2: Cloud Guide
    doc2_content = """# Cloud Computing Guide

## Overview
Cloud computing delivers computing services over the internet.

## Major Providers
1. AWS (Amazon Web Services)
2. Google Cloud Platform (GCP)
3. Microsoft Azure

## Key Services
- Compute (VMs, Containers)
- Storage (S3, Cloud Storage)
- Databases (RDS, Cloud SQL)
- AI/ML Services

## Benefits
- Scalability
- Cost efficiency
- Global availability

Keywords: cloud, AWS, GCP, Azure, containers, kubernetes
"""

    for i, content in enumerate([doc1_content, doc2_content], 1):
        import tempfile
        
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(content)
            temp_path = f.name
        
        try:
            with open(temp_path, "rb") as f:
                files = {"file": (f"seed_document_{i}.txt", f, "text/plain")}
                
                response = requests.post(
                    f"{API_V1_URL}/documents/",
                    headers=headers,
                    files=files,
                    timeout=60
                )
            
            if response.status_code in [200, 201]:
                doc = response.json()
                documents.append(doc)
                print(f"   ✅ Uploaded document {i}: {doc['id'][:8]}...")
            else:
                print(f"   ⚠️ Failed to upload document {i}: {response.status_code}")
        
        finally:
            os.unlink(temp_path)
    
    return documents


def wait_for_document_processing(documents: list, token: str, user_id: str, org_id: str):
    """Wait for documents to finish processing."""
    if not documents:
        return
    
    print("\n⏳ Waiting for document processing...")
    
    headers = {
        "Authorization": f"Bearer {token}",
        "X-User-Id": user_id
    }
    if org_id:
        headers["X-Org-Id"] = org_id
    
    for doc in documents:
        doc_id = doc["id"]
        
        for _ in range(30):  # 60 seconds
            response = requests.get(
                f"{API_V1_URL}/documents/{doc_id}",
                headers=headers,
                timeout=30
            )
            
            if response.status_code == 200:
                status = response.json().get("status")
                if status == "completed":
                    print(f"   ✅ Document {doc_id[:8]}... completed")
                    break
                if status == "failed":
                    print(f"   ❌ Document {doc_id[:8]}... failed")
                    break
            
            time.sleep(2)


def main():
    print("\n" + "=" * 60)
    print("Leepi.ai - Seed Test Data")
    print("=" * 60)
    
    # Wait for backend
    if not wait_for_backend():
        sys.exit(1)
    
    # Create test user
    auth_data = create_test_user()
    token = auth_data["access_token"]
    
    # Get user info
    me_response = requests.get(
        f"{API_V1_URL}/auth/me",
        headers={"Authorization": f"Bearer {token}"},
        timeout=30
    )
    
    if me_response.status_code != 200:
        print(f"❌ Failed to get user info: {me_response.text}")
        sys.exit(1)
    
    user_info = me_response.json()
    user_id = user_info["id"]
    org_id = user_info.get("org_id", "")
    
    print(f"   User ID: {user_id[:8]}...")
    print(f"   Org ID: {org_id[:8] if org_id else 'None'}...")
    
    # Upload sample documents
    documents = upload_sample_documents(token, user_id, org_id)
    
    # Wait for processing
    wait_for_document_processing(documents, token, user_id, org_id)
    
    print("\n" + "=" * 60)
    print("✅ Test data seeding complete!")
    print("=" * 60)
    print(f"\n   Test User: {TEST_EMAIL}")
    print(f"   Password: {TEST_PASSWORD}")
    print(f"   Documents: {len(documents)}")
    print("\nYou can now run E2E tests with:")
    print("   python scripts/run_e2e_tests.py --local")
    print()


if __name__ == "__main__":
    main()
