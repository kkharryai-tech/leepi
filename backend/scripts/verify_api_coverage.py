import requests
import json
import sys
from tabulate import tabulate
from concurrent.futures import ThreadPoolExecutor

BASE_URL = "http://localhost:8000"
HEADERS = {
    "X-User-Id": "dev-user",
    "X-Org-Id": "dev-org",
    "Content-Type": "application/json"
}

def get_openapi_schema():
    try:
        response = requests.get(f"{BASE_URL}/openapi.json")
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"Failed to fetch OpenAPI schema: {e}")
        sys.exit(1)

def test_endpoint(path, method):
    url = f"{BASE_URL}{path}"
    try:
        if method == "get":
            response = requests.get(url, headers=HEADERS, timeout=5)
            return {
                "method": method.upper(),
                "path": path,
                "status": response.status_code,
                "result": "PASS" if response.status_code < 500 else "FAIL"
            }
    except Exception as e:
        return {
            "method": method.upper(),
            "path": path,
            "status": "ERR",
            "result": f"ERROR: {str(e)}"
        }
    return None

def main():
    schema = get_openapi_schema()
    paths = schema.get("paths", {})
    
    endpoints_to_test = []
    skipped = []

    print(f"Found {len(paths)} paths in OpenAPI schema.")

    for path, methods in paths.items():
        for method in methods:
            if method == "get":
                # Skip paths with parameters for now as we don't have valid IDs
                if "{" in path:
                    skipped.append((method.upper(), path, "Requires Path Params"))
                    continue
                endpoints_to_test.append((path, method))

    print(f"Testing {len(endpoints_to_test)} GET endpoints...")
    print(f"Skipping {len(skipped)} endpoints requiring path parameters.")

    results = []
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(test_endpoint, path, method) for path, method in endpoints_to_test]
        for future in futures:
            res = future.result()
            if res:
                results.append(res)

    # Sort results
    results.sort(key=lambda x: x["path"])

    # Print Report
    print("\n=== API VERIFICATION REPORT ===")
    print(tabulate(results, headers="keys", tablefmt="grid"))
    
    print("\n=== SKIPPED ENDPOINTS ===")
    print(tabulate(skipped, headers=["Method", "Path", "Reason"], tablefmt="grid"))

    # Summary
    passed = len([r for r in results if r["result"] == "PASS"])
    failed = len([r for r in results if r["result"] == "FAIL"])
    print(f"\nTotal Tested: {len(results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

if __name__ == "__main__":
    main()
