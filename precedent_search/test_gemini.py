import getpass
from google import genai

print("=== GEMINI API CONNECTIVITY TEST ===")

key = getpass.getpass("Gemini API key: ").strip()

if not key:
    raise ValueError("API key is required")

client = genai.Client(api_key=key)

print("Connecting to Gemini...", flush=True)

response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents="Reply only with GEMINI CONNECTION SUCCESSFUL"
)

print(response.text)

if "GEMINI CONNECTION SUCCESSFUL" in (response.text or ""):
    print("\nGEMINI API TEST PASSED")
else:
    print("\nREVIEW API RESPONSE")
