from sentence_transformers import SentenceTransformer

print("Loading Transformer model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

texts = [
    "Cheque dishonour under Section 138",
    "Negotiable Instruments Act cheque bounce case",
    "Motor vehicle accident compensation"
]

embeddings = model.encode(
    texts,
    normalize_embeddings=True
)

print("Embedding shape:", embeddings.shape)
print("Maximum sequence length:", model.max_seq_length)
print("Embedding dimension:", model.get_sentence_embedding_dimension())

print("\nSemantic similarity:")
print(embeddings @ embeddings.T)

print("\nTRANSFORMER MODEL READY")
