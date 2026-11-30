import getpass
import json
import httpx

print("=== GEMINI DIRECT REST API TEST ===", flush=True)

key = getpass.getpass("Paste Gemini API key: ").strip()

if not key or any(c.isspace() for c in key):
    raise ValueError("Invalid key format")

url = "https://generativelanguage.googleapis.com/v1beta/models"

headers = {
    "x-goog-api-key": key,
    "Accept": "application/json"
}

print("API key length:", len(key))
print("Connecting directly to Google...", flush=True)

try:
    with httpx.Client(timeout=30) as client:

        response = client.get(
            url,
            headers=headers
        )

        print("HTTP Status:", response.status_code)

        if response.status_code == 200:

            data = response.json()

            print("\nAUTHENTICATION SUCCESSFUL")
            print("\nAvailable generative models:")

            for model in data.get("models", []):
                if "generateContent" in model.get(
                    "supportedGenerationMethods", []
                ):
                    print(model["name"])

            print("\nGEMINI REST API TEST PASSED")

        else:
            print("\nAPI REQUEST FAILED")
            print(response.text.replace(
                key, "[REDACTED]"
            )[:2000])

except httpx.HTTPError as e:
    print(str(e).replace(key, "[REDACTED]"))
