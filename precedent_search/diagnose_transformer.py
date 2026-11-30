import time
import sys

print("STEP 1: Python started", flush=True)
print(sys.version, flush=True)

start = time.time()

print("STEP 2: Importing PyTorch...", flush=True)
import torch
torch.set_num_threads(2)
print("PyTorch loaded:", time.time()-start, "seconds", flush=True)

print("STEP 3: Importing Sentence Transformers...", flush=True)
from sentence_transformers import SentenceTransformer
print("Sentence Transformers loaded", flush=True)

print("STEP 4: Loading MiniLM model...", flush=True)
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)
print("Model loaded successfully", flush=True)

print("STEP 5: Generating embeddings...", flush=True)
vectors = model.encode(
    ["Cheque dishonour under Section 138"],
    normalize_embeddings=True
)

print("Embedding shape:", vectors.shape, flush=True)
print("M8 TRANSFORMER TEST PASSED", flush=True)
