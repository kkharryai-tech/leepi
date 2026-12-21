#!/usr/bin/env python3
"""
Script to add superuser protection to admin router debug endpoints.
"""
import re

# Read the file
with open("/Users/harrykk/llm-1/backend/app/platform/admin_router.py", "r") as f:
    content = f.read()

# List of function signatures that need updating
replacements = [
    # Fix the health endpoint formatting
    (
        r'@router\.get\("/health"\)\nasync def admin_health\(_: User = Depends\(require_superuser\)\):\n\n    """Admin health check endpoint\."""',
        '@router.get("/health")\nasync def admin_health(_: User = Depends(require_superuser)):\n    """Admin health check endpoint. Requires superuser access."""'
    ),
    # debug_chunks
    (
        r'@router\.get\("/debug/chunks/\{document_id\}"\)\nasync def debug_chunks\(document_id: str\):',
        '@router.get("/debug/chunks/{document_id}")\nasync def debug_chunks(document_id: str, _: User = Depends(require_superuser)):'
    ),
    # debug_storage
    (
        r'@router\.get\("/debug/storage/\{org_id\}"\)\nasync def debug_storage\(org_id: str\):',
        '@router.get("/debug/storage/{org_id}")\nasync def debug_storage(org_id: str, _: User = Depends(require_superuser)):'
    ),
    # debug_storage_file
    (
        r'@router\.get\("/debug/storage/file/\{path:path\}"\)\nasync def debug_storage_file\(path: str\):',
        '@router.get("/debug/storage/file/{path:path}")\nasync def debug_storage_file(path: str, _: User = Depends(require_superuser)):'
    ),
    # debug_qdrant (with multiple params)
    (
        r'@router\.get\("/debug/qdrant/\{org_id\}"\)\nasync def debug_qdrant\(org_id: str, limit: int = 10\):',
        '@router.get("/debug/qdrant/{org_id}")\nasync def debug_qdrant(org_id: str, limit: int = 10, _: User = Depends(require_superuser)):'
    ),
    # debug_qdrant_config
    (
        r'@router\.get\("/debug/qdrant/config"\)\nasync def debug_qdrant_config\(\):',
        '@router.get("/debug/qdrant/config")\nasync def debug_qdrant_config(_: User = Depends(require_superuser)):'
    ),
    # create_org_id_index
    (
        r'@router\.post\("/debug/qdrant/create-org-index"\)\nasync def create_org_id_index\(\):',
        '@router.post("/debug/qdrant/create-org-index")\nasync def create_org_id_index(_: User = Depends(require_superuser)):'
    ),
    # debug_document
    (
        r'@router\.get\("/debug/document/\{document_id\}"\)\nasync def debug_document\(document_id: str\):',
        '@router.get("/debug/document/{document_id}")\nasync def debug_document(document_id: str, _: User = Depends(require_superuser)):'
    ),
    # debug_documents_list
    (
        r'@router\.get\("/debug/documents/list"\)\nasync def debug_documents_list\(limit: int = 20\):',
        '@router.get("/debug/documents/list")\nasync def debug_documents_list(limit: int = 20, _: User = Depends(require_superuser)):'
    ),
    # debug_storage_config
    (
        r'@router\.get\("/debug/storage-config"\)\nasync def debug_storage_config\(\):',
        '@router.get("/debug/storage-config")\nasync def debug_storage_config(_: User = Depends(require_superuser)):'
    ),
    # test_r2_upload
    (
        r'@router\.post\("/debug/test-r2-upload"\)\nasync def test_r2_upload\(\):',
        '@router.post("/debug/test-r2-upload")\nasync def test_r2_upload(_: User = Depends(require_superuser)):'
    ),
]

# Apply replacements
for pattern, replacement in replacements:
    content = re.sub(pattern, replacement, content)

# Write back
with open("/Users/harrykk/llm-1/backend/app/platform/admin_router.py", "w") as f:
    f.write(content)

print("✅ Successfully added superuser protection to all admin endpoints")
