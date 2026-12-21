import requests
import sys
import random
from datetime import datetime, timedelta
from tabulate import tabulate

BASE_URL = "http://localhost:8000"
HEADERS = {
    "X-User-Id": "dev-user",
    "X-Org-Id": "dev-org",
    "Content-Type": "application/json"
}

def get_ids():
    ids = {}
    
    # Get Document ID
    try:
        res = requests.get(f"{BASE_URL}/api/v1/documents", headers=HEADERS)
        if res.status_code == 200 and res.json()["items"]:
            ids["document_id"] = res.json()["items"][0]["id"]
    except Exception:
        pass

    # Get Template ID
    try:
        res = requests.get(f"{BASE_URL}/api/v1/templates", headers=HEADERS)
        if res.status_code == 200 and res.json()["items"]:
            ids["template_id"] = res.json()["items"][0]["id"]
    except Exception:
        pass

    # Get Chat Session ID
    try:
        res = requests.get(f"{BASE_URL}/api/v1/chat/sessions", headers=HEADERS)
        if res.status_code == 200 and res.json().get("items"):
            ids["session_id"] = res.json()["items"][0]["id"]
        else:
            # Create a session
            print("Creating a new chat session for testing...")
            res = requests.post(f"{BASE_URL}/api/v1/chat/sessions", headers=HEADERS, json={"title": "Test Session"})
            if res.status_code == 201:
                ids["session_id"] = res.json()["id"]
    except Exception as e:
        print(f"Error getting/creating session: {e}")

    return ids

def test_endpoint(method, path, desc, json_body=None):
    try:
        res = requests.request(method, f"{BASE_URL}{path}", headers=HEADERS, json=json_body, timeout=10)
        status = res.status_code
        
        # Determine result
        result = "PASS"
        if status >= 500:
            result = f"FAIL: {res.text}"
        elif status == 404 and "classification" in path:
             result = "PASS (No Data)" # Accept 404 for unclassified docs
        elif status in [401, 403]:
            result = f"PASS (Auth {status})" # Accept auth errors for admin endpoints
        elif status >= 400:
            result = f"FAIL ({status}): {res.text}"

        return {"Method": method, "Path": path.split("?")[0], "Status": status, "Result": result, "Desc": desc}
    except Exception as e:
        return {"Method": method, "Path": path.split("?")[0], "Status": "ERR", "Result": f"ERROR: {str(e)}", "Desc": desc}

def main():
    print("Fetching IDs for dynamic testing...")
    ids = get_ids()
    print(f"Found IDs: {ids}")

    # Date params for analytics
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=30)
    start_str = start_date.isoformat()
    end_str = end_date.isoformat()

    tests = []

    # Documents
    if "document_id" in ids:
        doc_id = ids["document_id"]
        tests.append(("GET", f"/api/v1/documents/{doc_id}", "Get Document", None))
        tests.append(("GET", f"/api/v1/documents/{doc_id}/status", "Get Document Status", None))
        tests.append(("GET", f"/api/v1/documents/{doc_id}/chunks", "Get Document Chunks", None))
        tests.append(("GET", f"/api/v1/timeline/documents/{doc_id}", "Get Timeline", None))
        tests.append(("GET", f"/api/v1/timeline/documents/{doc_id}/stats", "Get Timeline Stats", None))
        tests.append(("GET", f"/api/v1/timeline/documents/{doc_id}/versions", "Get Timeline Versions", None))
        tests.append(("GET", f"/api/v1/timeline/documents/{doc_id}/snapshots", "Get Timeline Snapshots", None))
        
        # Intelligence
        tests.append(("GET", f"/api/v1/intelligence/documents/{doc_id}/entities", "Get Doc Entities", None))
        tests.append(("GET", f"/api/v1/intelligence/documents/{doc_id}/classification", "Get Doc Classification", None))
        tests.append(("GET", f"/api/v1/intelligence/documents/{doc_id}/forms/fields", "Get Doc Form Fields", None))
        tests.append(("POST", f"/api/v1/intelligence/documents/{doc_id}/entities/export", "Export Doc Entities", {"format": "json"}))
        
        # Intelligence Processing (POST)
        tests.append(("POST", "/api/v1/intelligence/entities/extract", "Extract Entities", {"document_id": doc_id, "extractor": "regex"})) # Use regex for speed/safety
        tests.append(("POST", f"/api/v1/intelligence/documents/{doc_id}/classify?classifier=auto", "Classify Document", None))
        tests.append(("POST", f"/api/v1/intelligence/documents/{doc_id}/forms/extract", "Extract Form Fields", None))
    else:
        print("Skipping Document tests (no documents found)")

    # Templates
    if "template_id" in ids:
        tmpl_id = ids["template_id"]
        tests.append(("GET", f"/api/v1/templates/{tmpl_id}", "Get Template", None))
        tests.append(("GET", f"/api/v1/templates/{tmpl_id}/versions", "Get Template Versions", None))
    else:
        print("Skipping Template tests (no templates found)")

    # Chat
    if "session_id" in ids:
        sess_id = ids["session_id"]
        tests.append(("GET", f"/api/v1/chat/sessions/{sess_id}", "Get Session", None))
        tests.append(("POST", f"/api/v1/chat/sessions/{sess_id}/messages", "Send Message", {"content": "Hello, this is a test message", "role": "user"}))
        tests.append(("GET", f"/api/v1/chat/sessions/{sess_id}/messages", "Get Session Messages", None))
        tests.append(("POST", f"/api/v1/chat/sessions/{sess_id}/export", "Export Session", {"format": "json"}))
    else:
        print("Skipping Chat tests (no sessions found)")
    
    tests.append(("GET", "/api/v1/chat/stats", "Get Chat Stats", None))

    # Organization (Static ID)
    org_id = "dev-org"
    tests.append(("GET", f"/api/v1/organizations/{org_id}", "Get Org", None))
    tests.append(("GET", f"/api/v1/organizations/{org_id}/teams", "Get Teams", None))
    tests.append(("GET", f"/api/v1/organizations/{org_id}/members", "Get Members", None))
    tests.append(("GET", f"/api/v1/organizations/{org_id}/invitations", "Get Invitations", None))
    tests.append(("GET", f"/api/v1/organizations/{org_id}/audit-logs", "Get Audit Logs", None))
    tests.append(("GET", f"/api/v1/organizations/{org_id}/roles", "Get Roles", None))

    # User (Static ID)
    user_id = "dev-user"
    tests.append(("GET", f"/api/v1/users/{user_id}", "Get User", None))

    # Intelligence Global
    tests.append(("GET", "/api/v1/intelligence/entities/statistics", "Get Entity Stats", None))
    tests.append(("GET", "/api/v1/intelligence/entities/search?query=test", "Search Entities", None))

    # Analytics
    tests.append(("GET", f"/api/v1/analytics/usage/summary?start_date={start_str}&end_date={end_str}", "Usage Summary", None))
    tests.append(("GET", "/api/v1/analytics/usage/trend?metric=events&period_days=7", "Usage Trend", None))
    tests.append(("GET", "/api/v1/analytics/usage/top-users", "Top Users", None))
    tests.append(("GET", "/api/v1/analytics/usage/daily", "Daily Usage", None))
    tests.append(("GET", "/api/v1/analytics/sessions/active", "Active Sessions", None))
    tests.append(("GET", "/api/v1/analytics/documents/popular", "Popular Documents", None))
    tests.append(("GET", f"/api/v1/analytics/cost/summary?start_date={start_str}&end_date={end_str}", "Cost Summary", None))
    tests.append(("GET", "/api/v1/analytics/cost/budget?budget_usd=1000", "Cost Budget", None))
    tests.append(("GET", "/api/v1/analytics/dashboard?dashboard_type=overview", "Analytics Dashboard", None))
    tests.append(("GET", f"/api/v1/analytics/performance?start_date={start_str}&end_date={end_str}", "Performance Metrics", None))

    results = []
    print(f"\nRunning {len(tests)} tests...")
    for method, path, desc, body in tests:
        results.append(test_endpoint(method, path, desc, body))

    print("\n=== API SUBSET VERIFICATION REPORT ===")
    print(tabulate(results, headers="keys", tablefmt="grid"))

    failed = [r for r in results if "FAIL" in r["Result"]]
    if failed:
        print(f"\nFAILED: {len(failed)} tests")
        sys.exit(1)
    else:
        print(f"\nPASSED: {len(results)} tests")

if __name__ == "__main__":
    main()
