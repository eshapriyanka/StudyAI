"""
retriever.py
A TF-IDF + cosine-similarity dense-style retriever for the RAG pipeline.

Note on design choice: this benchmark uses a sparse TF-IDF retriever rather
than a neural embedding model so the full pipeline runs deterministically
with no external model downloads. The attack/defense logic implemented here
operates on retriever scores generically, so swapping in a real embedding
model (e.g. sentence-transformers/all-MiniLM-L6-v2, as used in the original
PoisonedRAG paper) is a drop-in change -- see README "Extensions" section.
"""

import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class Retriever:
    def __init__(self, documents):
        """
        documents: list of (doc_id, text) tuples
        """
        self.doc_ids = [d[0] for d in documents]
        self.texts = [d[1] for d in documents]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform(self.texts)

    def rebuild(self, documents):
        """Rebuild the index from scratch (used after injecting poisoned docs)."""
        self.doc_ids = [d[0] for d in documents]
        self.texts = [d[1] for d in documents]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform(self.texts)

    def retrieve(self, query, top_k=5):
        """
        Returns list of (doc_id, text, score) sorted by descending similarity.
        """
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.doc_matrix)[0]
        ranked_idx = np.argsort(-sims)[:top_k]
        return [(self.doc_ids[i], self.texts[i], float(sims[i])) for i in ranked_idx]


if __name__ == "__main__":
    import os
    _here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(_here, "..", "data", "clean_docs.json")) as f:
        docs = [tuple(x) for x in json.load(f)]

    r = Retriever(docs)
    results = r.retrieve("When was the Eiffel Tower completed?", top_k=3)
    for doc_id, text, score in results:
        print(f"{doc_id} ({score:.3f}): {text}")
