import getpass
from qdrant_client import QdrantClient

print("=== M9 STATUS CHECK ===", flush=True)

url = input("Qdrant cluster URL: ").strip()
key = getpass.getpass("Qdrant API key: ")

print("Connecting to Qdrant...", flush=True)

client = QdrantClient(
    url=url,
    api_key=key,
    timeout=30
)

collections = client.get_collections()

print("Connection successful")
print("Available collections:", collections)

name = "barrister_precedent_minilm_v1"

if not client.collection_exists(name):
    print("M9 COLLECTION NOT CREATED")
    client.close()
    raise SystemExit(0)

info = client.get_collection(name)

count = client.count(
    collection_name=name,
    exact=True
).count

print("\n=== M9 STATUS ===")
print("Collection:", name)
print("Status:", info.status.value)
print("Total vectors:", count)
print("Indexed vectors:", info.indexed_vectors_count)
print("Dimensions:", info.config.params.vectors.size)
print("Distance:", info.config.params.vectors.distance.value)
print("HNSW configuration:", info.config.hnsw_config)

if count != 10000:
    print("RESULT: VECTOR UPLOAD INCOMPLETE")
elif (info.indexed_vectors_count or 0) < count:
    print("RESULT: HNSW INDEXING NOT FULLY COMPLETED")
elif info.status.value != "green":
    print("RESULT: COLLECTION NOT YET HEALTHY")
else:
    print("RESULT: UPLOAD AND INDEXING COMPLETED")

client.close()
