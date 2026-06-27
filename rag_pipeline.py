import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


class RAG:
    def __init__(self):
        self.index = None
        self.text_chunks = []

    def create_index(self, chunks):
        self.text_chunks = chunks

        embeddings = embedding_model.encode(chunks)
        dim = embeddings.shape[1]

        self.index = faiss.IndexFlatL2(dim)
        self.index.add(np.array(embeddings))

    def retrieve(self, query, k=5):
        query_embedding = embedding_model.encode([query])
        distances, indices = self.index.search(
        np.array(query_embedding), k
        )

        chunks = [self.text_chunks[i] for i in indices[0]]
        scores = distances[0]  # similarity / distance scores
        idxs = indices[0]

        return chunks, scores, idxs

    
    