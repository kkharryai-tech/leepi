import sys
import os
import asyncio
import json

# Add backend directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

# Mock DATABASE_URL
if "DATABASE_URL" not in os.environ:
    if "DATABASE_URL" not in os.environ:
        print("WARNING: DATABASE_URL not set, app initialization might fail")

from app.platform.config.settings import get_settings
from app.platform.vector.qdrant import QdrantVectorStore

async def verify_app_logic():
    settings = get_settings()
    print(f"Configuration:")
    print(f"- URL: {settings.qdrant_url}")
    print(f"- Collection: {settings.qdrant_collection}")
    print(f"- Vector Size: {settings.qdrant_vector_size}")
    
    store = QdrantVectorStore(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        collection=settings.qdrant_collection,
        vector_size=settings.qdrant_vector_size
    )
    
    print("\nTesting retrieval...")
    try:
        # We need a valid ID from the previous inspection
        # ID: 42ab3c0a-941b-4824-9087-abd3ba6ce42f (Apollo text)
        test_id = "42ab3c0a-941b-4824-9087-abd3ba6ce42f"
        
        results = await store.get([test_id])
        
        if not results:
            print("❌ No results found for test ID.")
            return
            
        result = results[0]
        print("✅ Result found!")
        print(f"ID: {result.id}")
        print(f"Content (parsed): {result.content[:100]}...")
        print("Metadata (parsed):")
        print(json.dumps(result.metadata, indent=2))
        
        if result.content and "Apollo" in result.content:
            print("\nSUCCESS: Content parsed correctly from 'page_content'!")
        else:
            print("\nWARNING: Content might be empty or incorrect.")
            
    except Exception as e:
        print(f"\n❌ Error: {e}")
    finally:
        await store.close()

if __name__ == "__main__":
    asyncio.run(verify_app_logic())
