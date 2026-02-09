"""
Test script to verify Azure Anthropic Claude API connection.
Run with: uv run python test_azure_claude.py
"""

import os
import sys
import httpx
from dotenv import load_dotenv

def test_azure_claude():
    # Load environment variables
    load_dotenv()
    
    # Get configuration
    endpoint = os.getenv("ANTHROPIC_ENDPOINT")
    deployment = os.getenv("ANTHROPIC_DEPLOYMENT")
    api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY")
    version = os.getenv("ANTHROPIC_VERSION", "2023-06-01")
    
    print("=" * 60)
    print("Azure Anthropic Claude API Test")
    print("=" * 60)
    print(f"Endpoint: {endpoint}")
    print(f"Deployment: {deployment}")
    print(f"API Key: {'✓ Found' if api_key else '✗ Missing'}")
    print(f"Anthropic Version: {version}")
    print("=" * 60)
    
    if not endpoint:
        print("❌ ERROR: ANTHROPIC_ENDPOINT not found in .env")
        sys.exit(1)
    
    if not api_key:
        print("❌ ERROR: Neither ANTHROPIC_API_KEY nor AZURE_OPENAI_API_KEY found in .env")
        sys.exit(1)
    
    # Build the messages URL
    if "/anthropic/v1" in endpoint:
        # Azure Anthropic Foundry pattern
        messages_url = f"{endpoint.rstrip('/')}/messages"
    elif "/anthropic/" in endpoint:
        messages_url = f"{endpoint.rstrip('/')}/v1/messages"
    else:
        # Fallback to standard pattern
        messages_url = f"{endpoint.rstrip('/')}/anthropic/v1/messages"
    
    print(f"\nMessages URL: {messages_url}\n")
    
    # Build headers
    headers = {
        "content-type": "application/json",
        "x-api-key": api_key,
        "api-key": api_key,
    }
    if version:
        headers["anthropic-version"] = version
    
    # Build test request
    payload = {
        "model": deployment or "claude-sonnet-4-5-saarathi02",
        "max_tokens": 100,
        "messages": [
            {
                "role": "user",
                "content": "Say 'Hello from Azure!' if you can read this."
            }
        ]
    }
    
    print("Sending test request...")
    print(f"Model: {payload['model']}\n")
    
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                messages_url,
                headers=headers,
                json=payload
            )
            
            print(f"Status Code: {response.status_code}")
            print(f"Response Headers: {dict(response.headers)}\n")
            
            if response.status_code == 200:
                print("✅ SUCCESS! API connection working.")
                result = response.json()
                
                # Extract and display the response
                if "content" in result and len(result["content"]) > 0:
                    message = result["content"][0].get("text", "")
                    print(f"\nClaude's Response: {message}")
                
                print(f"\nFull Response:\n{response.text}")
                return True
            else:
                print("❌ FAILED! API returned an error.")
                print(f"\nResponse Body:\n{response.text}")
                
                # Parse error if possible
                try:
                    error_data = response.json()
                    if "error" in error_data:
                        print(f"\nError Code: {error_data['error'].get('code')}")
                        print(f"Error Message: {error_data['error'].get('message')}")
                except:
                    pass
                
                return False
                
    except httpx.ConnectError as e:
        print(f"❌ CONNECTION ERROR: Could not connect to {messages_url}")
        print(f"Details: {e}")
        return False
    except httpx.TimeoutException as e:
        print(f"❌ TIMEOUT ERROR: Request took too long")
        print(f"Details: {e}")
        return False
    except Exception as e:
        print(f"❌ UNEXPECTED ERROR: {type(e).__name__}")
        print(f"Details: {e}")
        return False
    
    

if __name__ == "__main__":
    success = test_azure_claude()
    sys.exit(0 if success else 1)
