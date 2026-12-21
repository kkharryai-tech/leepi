import sys
import os

# Add backend directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

# Mock DATABASE_URL with a valid ASYNC connection string to satisfy app.platform.__init__
if "DATABASE_URL" not in os.environ:
    if "DATABASE_URL" not in os.environ:
        print("WARNING: DATABASE_URL not set, some checks might fail if they depend on DB")

from app.platform.config.settings import get_settings

def check_config():
    settings = get_settings()
    print(f"Vector Provider: {settings.vector_provider}")
    print(f"Qdrant URL: {settings.qdrant_url}")
    print(f"Qdrant Collection: {settings.qdrant_collection}")
    
    # Check if API key is set (don't print the actual key)
    if settings.qdrant_api_key:
        print("Qdrant API Key: SET")
        # Verify it's the cloud key (check first few chars)
        if settings.qdrant_api_key.startswith("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"):
            print("Qdrant API Key: MATCHES CLOUD KEY")
        else:
            print("Qdrant API Key: DOES NOT MATCH CLOUD KEY")
    else:
        print("Qdrant API Key: NOT SET")

if __name__ == "__main__":
    check_config()
