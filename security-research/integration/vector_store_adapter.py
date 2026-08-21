"""
vector_store_adapter.py

This is your ACTUAL vector_store.py logic, unchanged in structure --
only the embeddings backend is swapped (HuggingFaceEmbeddings ->
LocalHashEmbeddings) so it runs inside this sandbox. On your machine,
swap LocalHashEmbeddings back for HuggingFaceEmbeddings and this file
becomes identical to your original.
"""

from langchain_community.vectorstores import FAISS

# --- SANDBOX VERSION (no internet to huggingface.co) ---
from local_embeddings import LocalHashEmbeddings

# --- YOUR MACHINE: uncomment these two lines and delete the import above ---
# from langchain_huggingface import HuggingFaceEmbeddings


def create_vector_store(chunks):
    if not chunks:
        return None

    # SANDBOX:
    embeddings = LocalHashEmbeddings(n_features=384)  # stand-in for MiniLM
    # YOUR MACHINE, use instead:
    # embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store
