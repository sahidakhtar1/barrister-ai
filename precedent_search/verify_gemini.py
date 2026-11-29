import os
import httpx

print("=== GEMINI API VERIFICATION ===", flush=True)

key = os.environ.get("GEMINI_API_KEY", "").strip()

print("API key length:", len(key))

if len(key) < 20 or any(c.isspace() for c in key):
    print("INVALID API KEY FORMAT")
    raise SystemExit(1)

response = httpx.get(
    "https://generativelanguage.googleapis.com/v1beta/models",
    headers={"x-goog-api-key": key},
    timeout=30
)

print("HTTP Status:", response.status_code)

if response.status_code == 200:
    print("\nAUTHENTICATION SUCCESSFUL")

    for model in response.json().get("models", []):
        if "generateContent" in model.get(
            "supportedGenerationMethods", []
        ):
            print(model["name"])

    print("\nGEMINI CONNECTION SUCCESSFUL")
else:
    print(response.text.replace(key, "[REDACTED]")[:2000])
    raise SystemExit(1)
