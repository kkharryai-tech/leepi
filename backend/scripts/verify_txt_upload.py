import requests
import sys
import os

# Configuration
API_URL = "https://api.example.com"
EMAIL = "test@example.com"
PASSWORD = "CHANGE_ME"
FILE_PATH = "test_upload.txt"

def main():
    print(f"Target API: {API_URL}")

    # 1. Login
    print("\n" + "="*50)
    print("🚀 Attempting Login")
    print("="*50)
    
    login_payload = {
        "email": EMAIL,
        "password": PASSWORD
    }
    
    try:
        response = requests.post(f"{API_URL}/api/v1/auth/login", json=login_payload)
        
        if response.status_code == 200:
            print("✅ Login successful")
            token = response.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}
            print("✅ Authenticated")
        else:
            print(f"❌ Login failed: {response.status_code} - {response.text}")
            sys.exit(1)
            
    except Exception as e:
        print(f"❌ Connection error: {e}")
        sys.exit(1)

    # 2. Upload Document
    print("\n" + "="*50)
    print(f"🚀 Uploading Document: {FILE_PATH}")
    print("="*50)

    if not os.path.exists(FILE_PATH):
        print(f"❌ File not found: {FILE_PATH}")
        sys.exit(1)

    try:
        with open(FILE_PATH, "rb") as f:
            files = {"file": (os.path.basename(FILE_PATH), f, "text/plain")}
            response = requests.post(
                f"{API_URL}/api/v1/documents/",
                headers=headers,
                files=files
            )

        if response.status_code == 200:
            doc = response.json()
            print("✅ Upload successful!")
            print(f"Document ID: {doc['id']}")
            print(f"Title: {doc['title']}")
            print(f"Status: {doc['status']}")
        else:
            print(f"❌ Upload failed: {response.status_code}")
            print(f"Response: {response.text}")
            sys.exit(1)

    except Exception as e:
        print(f"❌ Upload error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
