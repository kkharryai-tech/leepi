import os
import sys

from qdrant_client import QdrantClient

def check_cloud_connection():
    url = os.environ.get("QDRANT_URL", "")
    api_key = os.environ.get("QDRANT_API_KEY", "")
    if not url or not api_key:
        print("ERROR: Set QDRANT_URL and QDRANT_API_KEY environment variables")
        sys.exit(1)
    
    print(f"Connecting to Qdrant Cloud: {url}")
    
    try:
        client = QdrantClient(url=url, api_key=api_key, timeout=30)
        collections = client.get_collections()
        print("\nConnection Successful!")
        print(f"Collections found: {len(collections.collections)}")
        for collection in collections.collections:
            print(f"- {collection.name}")
            
            # Get collection info to see count
            info = client.get_collection(collection.name)
            print(f"  - Status: {info.status}")
            print(f"  - Points count: {info.points_count}")
            print(f"  - Vectors count: {info.vectors_count}")
            
    except Exception as e:
        print(f"\nConnection Failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    check_cloud_connection()
