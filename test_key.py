from dotenv import load_dotenv
import os
from anthropic import Anthropic

load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY")
print(f"API Key loaded: {api_key[:20]}..." if api_key else "NO API KEY FOUND")

try:
    client = Anthropic(api_key=api_key)
    # List available models
    print("\nTrying to make a test request...")
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=100,
        messages=[{"role": "user", "content": "Hello"}]
    )
    print("Success!")
except Exception as e:
    print(f"Error: {e}")
