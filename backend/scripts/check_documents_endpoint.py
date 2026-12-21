import requests
import sys

API_URL = "https://api.example.com"
EMAIL = "test@example.com"
PASSWORD = "CHANGE_ME"

def main():
    print(f"Checking API: {API_URL}")
    
    # 1. Login
    print("Logging in...")
    resp = requests.post(f"{API_URL}/api/v1/auth/login", json={
        "email": EMAIL,
        "password": PASSWORD
    })
    
    if resp.status_code != 200:
        print(f"❌ Login failed: {resp.text}")
        sys.exit(1)
        
    token = resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    print("✅ Login successful")

    # 2. Check Documents Endpoint (List)
    print("\nChecking GET /api/v1/documents/ ...")
    resp = requests.get(f"{API_URL}/api/v1/documents/", headers=headers)
    
    print(f"Status Code: {resp.status_code}")
    if resp.status_code == 200:
        data = resp.json()
        items = data.get("items", [])
        print(f"Total Documents: {data.get('total')}")
        print("\nLast 5 Documents:")
        for item in items[:5]:
            print(f"- [{item['status']}] {item['filename']} (ID: {item['id']})")
            
        # Check for specific PDF
        pdf_exists = any(i['filename'].endswith('.pdf') for i in items)
        if pdf_exists:
            print("\n✅ PDF Document FOUND in list!")
        else:
            print("\n❌ PDF Document NOT found in list.")
            
    elif resp.status_code == 500:
        print("❌ Documents endpoint returned 500. Table likely MISSING or schema error.")
        print(f"Error: {resp.text}")
    else:
        print(f"⚠️ Unexpected status: {resp.status_code}")
        print(f"Response: {resp.text}")

if __name__ == "__main__":
    main()
