import getpass
from google import genai

print("=== GEMINI API DIAGNOSTIC ===", flush=True)

key = getpass.getpass("Enter actual Gemini API key: ").strip()

if not key or any(c.isspace() for c in key):
    raise ValueError("Invalid API key format")

print("API key length:", len(key))
print("Checking available models...", flush=True)

client = genai.Client(
    api_key=key,
    vertexai=False
)

try:
    models = list(client.models.list())

    print("\nAPI CONNECTION SUCCESSFUL")
    print("\n=== AVAILABLE GENERATIVE MODELS ===")

    for model in models:
        actions = model.supported_actions or []

        if "generateContent" in actions:
            print(model.name)

    print("\nGEMINI MODEL DISCOVERY PASSED")

except Exception as e:
    print("\nCONNECTION FAILED")
    print(type(e).__name__)
    print(str(e).replace(key, "[REDACTED]")[:1000])
    raise SystemExit(1)
