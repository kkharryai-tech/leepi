import requests
import sys
import json

API_URL = "https://api.example.com"

def main():
    print(f"Checking Dependencies API: {API_URL}/health/dependencies")
    
    try:
        resp = requests.get(f"{API_URL}/health/dependencies")
        
        print(f"Status Code: {resp.status_code}")
        if resp.status_code == 200:
            data = resp.json()
            print("\nDependency Status:")
            print(json.dumps(data, indent=2))
            
            deps = data.get("dependencies", {})
            missing = [k for k, v in deps.items() if v.get("status") != "installed"]
            
            if missing:
                print(f"\n❌ Missing Dependencies: {', '.join(missing)}")
                sys.exit(1)
            else:
                print("\n✅ All dependencies installed!")
        else:
            print(f"❌ Failed to get dependencies: {resp.text}")
            sys.exit(1)
            
    except Exception as e:
        print(f"❌ Connection error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
