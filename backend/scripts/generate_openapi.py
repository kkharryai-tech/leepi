#!/usr/bin/env python3
"""
Generate OpenAPI schema JSON file for frontend TypeScript type generation.

Usage:
    python scripts/generate_openapi.py

Output:
    ../frontend/openapi.json
"""

import json
import sys
from pathlib import Path

# Add parent directory to path to import app
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.main import app


def generate_openapi_schema():
    """Generate OpenAPI schema and save to frontend directory."""

    # Get OpenAPI schema from FastAPI app
    schema = app.openapi()

    # Output path (backend/scripts/generate_openapi.py -> frontend/openapi.json)
    output_path = Path(__file__).parent.parent.parent / "frontend" / "openapi.json"

    # Ensure frontend directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write schema to file
    with open(output_path, "w") as f:
        json.dump(schema, f, indent=2)

    print(f"✅ OpenAPI schema generated successfully!")
    print(f"   Output: {output_path}")
    print(f"   Endpoints: {len(schema.get('paths', {}))}")
    print(f"   Schemas: {len(schema.get('components', {}).get('schemas', {}))}")
    print()
    print("Next steps:")
    print("1. cd frontend")
    print("2. npm run generate:types")
    print("3. Check generated types in: src/types/api.ts")


if __name__ == "__main__":
    try:
        generate_openapi_schema()
    except Exception as e:
        print(f"❌ Error generating OpenAPI schema: {e}", file=sys.stderr)
        sys.exit(1)
