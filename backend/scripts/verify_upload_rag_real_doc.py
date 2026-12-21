import os
import sys
import time
import requests
import json

# Configuration
API_URL = os.environ.get("API_URL", "https://api.example.com")
EMAIL = f"test_user_real_doc_{int(time.time())}@example.com"
PASSWORD = "Password123!"
PDF_PATH = "path/to/your/document.pdf"  # Update this path

def print_step(step):
    print(f"\n{'='*50}")
    print(f"🚀 {step}")
    print(f"{'='*50}")

def main():
    print(f"Target API: {API_URL}")
    
    if not os.path.exists(PDF_PATH):
        print(f"❌ PDF file not found: {PDF_PATH}")
        sys.exit(1)

    # 1. Try to Login first
    print_step("Attempting Login")
    resp = requests.post(f"{API_URL}/api/v1/auth/login", json={
        "email": "test@example.com",
        "password": "CHANGE_ME"
    })
    
    token = None
    if resp.status_code == 200:
        print("✅ Login successful")
        token = resp.json()["access_token"]
    else:
        print(f"⚠️ Login failed: {resp.text}. Attempting registration...")
        
        # 2. Register if login failed
        print_step("Registering User")
        resp = requests.post(f"{API_URL}/api/v1/auth/register", json={
            "email": "test@example.com",
            "password": "CHANGE_ME",
            "full_name": "Harry Corp"
        })
        if resp.status_code not in [200, 201]:
            print(f"❌ Registration failed: {resp.text}")
            sys.exit(1)
        print("✅ User registered. Logging in...")
        
        # Login again
        resp = requests.post(f"{API_URL}/api/v1/auth/login", json={
            "email": "test@example.com",
            "password": "CHANGE_ME"
        })
        if resp.status_code != 200:
            print(f"❌ Login after registration failed: {resp.text}")
            sys.exit(1)
        token = resp.json()["access_token"]

    headers = {"Authorization": f"Bearer {token}"}
    print("✅ Authenticated")

    # 2. Login (Already done above)
    # print_step("Logging In")
    # ...

    # 3. Upload Document
    print_step(f"Uploading Document: {PDF_PATH}")
    
    with open(PDF_PATH, "rb") as f:
        files = {
            "file": (os.path.basename(PDF_PATH), f, "application/pdf")
        }
        resp = requests.post(f"{API_URL}/api/v1/documents/", headers=headers, files=files)
    
    if resp.status_code not in [200, 201]:
        print(f"❌ Upload failed: {resp.text}")
        sys.exit(1)
    doc_id = resp.json()["id"]
    print(f"✅ Document uploaded (ID: {doc_id})")

    # 3a. Get User Info
    print("Fetching User Info...")
    resp = requests.get(f"{API_URL}/api/v1/auth/me", headers=headers)
    if resp.status_code != 200:
        print(f"❌ Get me failed: {resp.text}")
        sys.exit(1)
    user_info = resp.json()
    user_id = user_info["id"]
    org_id = user_info.get("org_id")
    
    # Add context headers required by chat endpoints
    headers["X-User-Id"] = user_id
    if org_id:
        headers["X-Org-Id"] = org_id

    # 4. Wait for Processing
    print_step("Waiting for Processing")
    # Wait longer for a real PDF
    for i in range(60):
        resp = requests.get(f"{API_URL}/api/v1/documents/{doc_id}", headers=headers)
        status = resp.json()["status"]
        print(f"Status: {status}")
        if status == "completed":
            print("✅ Processing complete")
            break
        if status == "failed":
            print("❌ Processing failed")
            sys.exit(1)
        time.sleep(2)
    else:
        print("❌ Timeout waiting for processing")
        sys.exit(1)

    # 5. Chat
    print_step("Testing RAG Chat")
    
    # 5a. Create Session
    print("Creating Chat Session...")
    resp = requests.post(f"{API_URL}/api/v1/chat/sessions", headers=headers, json={
        "title": "Test Session Real Doc",
        "collection_id": None
    })
    if resp.status_code != 201:
        print(f"❌ Create session failed: {resp.text}")
        sys.exit(1)
    session_id = resp.json()["id"]
    print(f"✅ Session created (ID: {session_id})")

    # 5b. Send Message
    query = "What is DiffBench?"
    print(f"Query: {query}")
    
    resp = requests.post(f"{API_URL}/api/v1/chat/sessions/{session_id}/messages", headers=headers, json={
        "content": query
    })
    
    if resp.status_code not in [200, 201]:
        print(f"❌ Chat failed (HTTP {resp.status_code}): {resp.text}")
        sys.exit(1)
        
    answer = resp.json()["content"]
    print(f"\nAnswer: {answer}")
    
    if len(answer) > 20:
        print("\n✅ Verification Successful: Received a substantial answer.")
    else:
        print("\n⚠️ Verification Warning: Answer seems too short.")

if __name__ == "__main__":
    main()
