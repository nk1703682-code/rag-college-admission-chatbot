import numpy as np
import pickle
import os

try:
    import faiss  # type: ignore
    _FAISS_AVAILABLE = True
except Exception:
    faiss = None
    _FAISS_AVAILABLE = False


def save_vector_db(chunks, embeddings):
    """Persist chunks and embeddings. If FAISS is available, also write a FAISS index.

    This allows the rest of the codebase to fall back to a NumPy-based search when
    FAISS is not installed (common on plain Windows/Python setups).
    """

    os.makedirs("vectorstore", exist_ok=True)

    # Always save chunks and raw embeddings
    with open("vectorstore/chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    np.save("vectorstore/embeddings.npy", np.array(embeddings).astype("float32"))

    # If FAISS is available, build and write the index as well
    if _FAISS_AVAILABLE:
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(np.array(embeddings).astype("float32"))
        faiss.write_index(index, "vectorstore/index.faiss")