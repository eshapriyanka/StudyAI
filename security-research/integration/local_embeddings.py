"""
local_embeddings.py

Drop-in stand-in for `langchain_huggingface.HuggingFaceEmbeddings`
(sentence-transformers/all-MiniLM-L6-v2), used because this sandbox's
network allowlist doesn't include huggingface.co (model weights can't be
downloaded here).

Implements the same interface LangChain's FAISS.from_documents() expects:
  - embed_documents(texts: List[str]) -> List[List[float]]
  - embed_query(text: str) -> List[float]

so `vector_store.py`'s `create_vector_store()` function works UNCHANGED
except for swapping the embeddings object -- everything downstream
(FAISS.from_documents, similarity_search, add_documents) is the real
LangChain/FAISS code your app uses.

TO USE YOUR REAL EMBEDDINGS: on your machine (with internet access to
huggingface.co), just import HuggingFaceEmbeddings from
langchain_huggingface instead of LocalHashEmbeddings here -- everything
else in this integration is unchanged.
"""

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from langchain_core.embeddings import Embeddings


class LocalHashEmbeddings(Embeddings):
    def __init__(self, n_features=384):
        # 384 dims to match all-MiniLM-L6-v2's output size, so downstream
        # FAISS index dimensionality matches what your real pipeline uses.
        self._vectorizer = HashingVectorizer(
            n_features=n_features, norm="l2", alternate_sign=False
        )

    def embed_documents(self, texts):
        vecs = self._vectorizer.transform(texts).toarray()
        return [v.tolist() for v in vecs]

    def embed_query(self, text):
        vec = self._vectorizer.transform([text]).toarray()[0]
        return vec.tolist()
