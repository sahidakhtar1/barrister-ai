import httpx
import getpass

host = (
    "https://6c6ae587-c0e9-48de-b4c3-"
    "7650d7f0c877.ap-northeast-2-0.aws.cloud.qdrant.io"
)

key = getpass.getpass("Database API key: ").strip()

for port in [":6333", ""]:

    for proxy in [True, False]:

        url = host + port + "/collections"

        print("\nTesting:", url, flush=True)
        print("Use environment proxy:", proxy)

        try:

            with httpx.Client(
                timeout=15,
                trust_env=proxy
            ) as client:

                response = client.get(
                    url,
                    headers={"api-key": key}
                )

                print("HTTP Status:", response.status_code)
                print("Server:", response.headers.get("server"))
                print("Response:", response.text[:500])

                if response.status_code == 200:
                    print("\nCONNECTION SUCCESSFUL")
                    print("Working endpoint:", host + port)
                    print("Use environment proxy:", proxy)
                    raise SystemExit(0)

        except httpx.HTTPError as e:
            print("Error:", str(e))

print("\nALL CONNECTION TESTS FAILED")
