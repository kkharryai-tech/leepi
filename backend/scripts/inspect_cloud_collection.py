import os
import sys
import json

from qdrant_client import QdrantClient

def inspect_collection():
    url = os.environ.get("QDRANT_URL", "")
    api_key = os.environ.get("QDRANT_API_KEY", "")
    if not url or not api_key:
        print("ERROR: Set QDRANT_URL and QDRANT_API_KEY environment variables")
        sys.exit(1)
    
    client = QdrantClient(url=url, api_key=api_key, timeout=30)
    
    collection_name = "documents"
    
    print(f"Inspecting collection: {collection_name}")
    
    try:
        # Get count
        count = client.count(collection_name)
        print(f"Total vectors: {count.count}")
        
        if count.count == 0:
            print("Collection is empty.")
            return

        # Scroll (list) some points
        points, _ = client.scroll(
            collection_name=collection_name,
            limit=3,
            with_payload=True,
            with_vectors=False
        )
        
        print(f"\nFound {len(points)} sample points:")
        for point in points:
            print("-" * 40)
            print(f"ID: {point.id}")
            print("Payload:")
            print(json.dumps(point.payload, indent=2))
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    inspect_collection()
