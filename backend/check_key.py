
import os
from dotenv import load_dotenv

load_dotenv()

key = os.getenv("OPENAI_API_KEY")
if key:
    print("OPENAI_API_KEY_FOUND")
    print(f"Key length: {len(key)}")
else:
    print("OPENAI_API_KEY_NOT_FOUND")
