from sentence_transformers import SentenceTransformer
import numpy as np

from dataset import documents


# Load embedding model
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Convert dataset into vectors
document_embeddings = embedding_model.encode(documents)


# Cosine similarity function
def cosine_similarity(a, b):

    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )


# Search function
def search_documents(query):

    # Convert user query into vector
    query_embedding = embedding_model.encode(query)

    scores = []

    # Compare query against all documents
    for emb in document_embeddings:

        score = cosine_similarity(
            query_embedding,
            emb
        )

        scores.append(score)

    # Best matching document index
    best_index = np.argmax(scores)

    return documents[best_index]