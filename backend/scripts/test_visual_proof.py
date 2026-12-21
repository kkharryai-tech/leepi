"""Visual Search E2E Proof — Upload PDF → Chat → Verify Modal query embedding + visual search."""

import os
import sys
import time
import json
import requests
import subprocess
from datetime import datetime

BASE_URL = "https://api.example.com"
EMAIL = "test@example.com"
PASSWORD = "CHANGE_ME"

# Create a real PDF with actual text content (not minimal empty PDF)
def create_test_pdf() -> str:
    """Create a real multi-page PDF with reportlab for visual search testing."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas

        path = "/tmp/visual_proof_test.pdf"
        c = canvas.Canvas(path, pagesize=letter)

        # Page 1
        c.setFont("Helvetica-Bold", 24)
        c.drawString(72, 700, "VISUAL SEARCH PROOF TEST")
        c.setFont("Helvetica", 12)
        c.drawString(72, 670, f"Generated: {datetime.now().isoformat()}")
        c.drawString(72, 640, "This PDF tests the all-Modal visual search pipeline.")
        c.drawString(72, 610, "ColPali on Modal T4 GPU embeds both pages AND queries.")
        c.drawString(72, 580, "Qdrant MaxSim performs server-side multi-vector search.")
        c.drawString(72, 550, "The 3-way RRF fusion combines semantic + BM25 + visual.")
        c.drawString(72, 500, "KEY FACT: The Eiffel Tower is 330 meters tall and was built in 1889.")
        c.drawString(72, 470, "KEY FACT: Mount Everest is 8,849 meters above sea level.")
        c.drawString(72, 440, "KEY FACT: The speed of light is 299,792,458 meters per second.")
        c.showPage()

        # Page 2 — table-like content
        c.setFont("Helvetica-Bold", 18)
        c.drawString(72, 700, "Financial Summary Q4 2025")
        c.setFont("Helvetica", 12)
        y = 660
        rows = [
            ("Revenue", "$4.2M"),
            ("Operating Expenses", "$2.8M"),
            ("Net Income", "$1.4M"),
            ("Growth Rate", "23%"),
            ("Customer Count", "15,200"),
        ]
        for label, value in rows:
            c.drawString(72, y, f"{label}: {value}")
            y -= 25
        c.showPage()

        c.save()
        print(f"[OK] Created test PDF: {path}")
        return path
    except ImportError:
        # Fallback: create a minimal PDF with raw bytes
        path = "/tmp/visual_proof_test.pdf"
        # Use fpdf2 if available
        try:
            from fpdf import FPDF
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 24)
            pdf.cell(0, 20, "VISUAL SEARCH PROOF TEST", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 12)
            pdf.cell(0, 10, f"Generated: {datetime.now().isoformat()}", new_x="LMARGIN", new_y="NEXT")
            pdf.cell(0, 10, "KEY FACT: The Eiffel Tower is 330 meters tall.", new_x="LMARGIN", new_y="NEXT")
            pdf.cell(0, 10, "KEY FACT: Mount Everest is 8,849 meters.", new_x="LMARGIN", new_y="NEXT")
            pdf.cell(0, 10, "KEY FACT: Speed of light is 299,792,458 m/s.", new_x="LMARGIN", new_y="NEXT")
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 18)
            pdf.cell(0, 20, "Financial Summary Q4 2025", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 12)
            for label, value in [("Revenue", "$4.2M"), ("Net Income", "$1.4M"), ("Growth", "23%")]:
                pdf.cell(0, 10, f"{label}: {value}", new_x="LMARGIN", new_y="NEXT")
            pdf.output(path)
            print(f"[OK] Created test PDF (fpdf2): {path}")
            return path
        except ImportError:
            print("[WARN] No PDF library. Using text file with .pdf extension.")
            with open(path, "w") as f:
                f.write("VISUAL SEARCH PROOF TEST\n\n")
                f.write("The Eiffel Tower is 330 meters tall and was built in 1889.\n")
                f.write("Mount Everest is 8,849 meters above sea level.\n")
            return path


def main():
    print("=" * 60)
    print("VISUAL SEARCH E2E PROOF — Production (Railway + Modal)")
    print("=" * 60)

    session = requests.Session()

    # 1. Login
    print("\n[1/6] Authenticating...")
    resp = session.post(f"{BASE_URL}/api/v1/auth/login", json={
        "email": EMAIL, "password": PASSWORD
    })
    assert resp.status_code == 200, f"Login failed: {resp.status_code} {resp.text}"
    data = resp.json()
    session.headers["Authorization"] = f"Bearer {data['access_token']}"

    me = session.get(f"{BASE_URL}/api/v1/auth/me").json()
    user_id = me["id"]
    org_id = me["org_id"]
    session.headers["X-User-Id"] = user_id
    session.headers["X-Org-Id"] = org_id
    print(f"  Logged in: {EMAIL} (org={org_id[:12]}...)")

    # 2. Upload PDF
    print("\n[2/6] Uploading test PDF...")
    pdf_path = create_test_pdf()
    with open(pdf_path, "rb") as f:
        resp = session.post(
            f"{BASE_URL}/api/v1/documents/",
            files={"file": ("visual_proof_test.pdf", f, "application/pdf")}
        )
    assert resp.status_code in [200, 201], f"Upload failed: {resp.status_code} {resp.text}"
    doc_id = resp.json()["id"]
    print(f"  Uploaded: {doc_id}")

    # 3. Wait for processing
    print("\n[3/6] Waiting for processing...")
    for i in range(60):
        time.sleep(3)
        resp = session.get(f"{BASE_URL}/api/v1/documents/{doc_id}")
        status = resp.json().get("status", "unknown")
        print(f"  Poll {i+1}: status={status}")
        if status == "completed":
            break
        if status == "failed":
            print(f"  [FAIL] Document processing failed!")
            sys.exit(1)
    else:
        print("  [FAIL] Timeout waiting for processing")
        sys.exit(1)

    # 4. Wait extra for visual indexing (background Phase 3)
    print("\n[4/6] Waiting 15s extra for visual indexing (Phase 3 background)...")
    time.sleep(15)

    # 5. Send chat query (triggers hybrid search with visual)
    print("\n[5/6] Sending chat query (triggers visual search)...")

    # Create chat session
    resp = session.post(f"{BASE_URL}/api/v1/chat/sessions", json={"title": "Visual Proof Test"})
    assert resp.status_code in [200, 201], f"Session create failed: {resp.status_code}"
    session_id = resp.json()["id"]

    # Send message (REST path — triggers full hybrid search)
    query = "What is the height of the Eiffel Tower and the revenue in Q4 2025?"
    resp = session.post(f"{BASE_URL}/api/v1/chat/sessions/{session_id}/messages", json={
        "content": query,
        "document_ids": [doc_id],
    })

    print(f"  Chat response: HTTP {resp.status_code}")
    if resp.status_code == 200:
        chat_data = resp.json()
        answer = chat_data.get("content", chat_data.get("response", ""))[:300]
        sources = chat_data.get("sources", [])
        print(f"  Answer: {answer}...")
        print(f"  Sources: {len(sources)} citation(s)")
    else:
        print(f"  Response: {resp.text[:300]}")

    # 6. Check Railway logs for visual search proof
    print("\n[6/6] Checking Railway logs for Modal visual search activity...")
    time.sleep(5)  # Give logs time to propagate

    try:
        result = subprocess.run(
            ["railway", "logs", "--since", "5m", "-n", "200", "--filter", "visual OR modal_embed"],
            capture_output=True, text=True, timeout=15
        )
        logs = result.stdout.strip()

        if not logs:
            print("  [WARN] No visual/modal logs found in last 5 minutes")
        else:
            lines = logs.strip().split("\n")
            print(f"  Found {len(lines)} visual/modal log lines:")

            # Categorize
            successes = [l for l in lines if "succeeded" in l.lower()]
            errors = [l for l in lines if "error" in l.lower() or "fail" in l.lower()]
            other = [l for l in lines if l not in successes and l not in errors]

            if successes:
                print(f"\n  === SUCCESSES ({len(successes)}) ===")
                for l in successes[:10]:
                    print(f"  {l}")

            if errors:
                print(f"\n  === ERRORS ({len(errors)}) ===")
                for l in errors[:5]:
                    print(f"  {l}")

            if other:
                print(f"\n  === OTHER ({len(other)}) ===")
                for l in other[:5]:
                    print(f"  {l}")
    except Exception as e:
        print(f"  [WARN] Could not check Railway logs: {e}")

    # Summary
    print("\n" + "=" * 60)
    print("VISUAL SEARCH PROOF SUMMARY")
    print("=" * 60)
    print(f"  PDF uploaded:     {doc_id}")
    print(f"  Processing:       completed")
    print(f"  Chat query:       HTTP {resp.status_code}")
    print(f"  Check logs above for 'modal_embed_query_succeeded'")
    print(f"  and 'visual_search' entries as proof.")
    print("=" * 60)

    # Cleanup
    try:
        os.remove(pdf_path)
    except Exception:
        pass


if __name__ == "__main__":
    main()
