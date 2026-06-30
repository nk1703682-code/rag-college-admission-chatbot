import pickle
import numpy as np
from pathlib import Path

# Try importing FAISS
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    faiss = None
    FAISS_AVAILABLE = False

from sentence_transformers import SentenceTransformer

from src.chunking import chunk_text
from src.vector_db import save_vector_db

# =========================
# Paths
# =========================
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
VECTORSTORE_DIR = ROOT_DIR / "vectorstore"

INDEX_PATH = VECTORSTORE_DIR / "index.faiss"
CHUNKS_PATH = VECTORSTORE_DIR / "chunks.pkl"
EMBEDDINGS_PATH = VECTORSTORE_DIR / "embeddings.npy"

# =========================
# Model
# =========================
model = SentenceTransformer("all-MiniLM-L6-v2")


# =========================
# Load Source Documents
# =========================
def load_text_sources():
    texts = []

    if not DATA_DIR.exists():
        return texts

    for file in DATA_DIR.rglob("*.txt"):
        try:
            texts.append(file.read_text(encoding="utf-8"))
        except Exception:
            pass

    return texts


# =========================
# Load Saved Files
# =========================
def load_chunks():
    if not CHUNKS_PATH.exists():
        return None

    with open(CHUNKS_PATH, "rb") as f:
        return pickle.load(f)


def load_embeddings():
    if not EMBEDDINGS_PATH.exists():
        return None

    return np.load(EMBEDDINGS_PATH)


def load_faiss_index():
    if not FAISS_AVAILABLE:
        return None

    if not INDEX_PATH.exists():
        return None

    return faiss.read_index(str(INDEX_PATH))


# =========================
# Build Vector Store
# =========================
def build_vector_store():

    texts = load_text_sources()

    if len(texts) == 0:
        raise Exception("No .txt files found inside data folder.")

    chunks = []

    for text in texts:
        chunks.extend(chunk_text(text))

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        show_progress_bar=True
    ).astype("float32")

    save_vector_db(chunks, embeddings)

    if FAISS_AVAILABLE:
        index = faiss.read_index(str(INDEX_PATH))
    else:
        index = embeddings

    return chunks, index


# =========================
# Ensure Vector Store Exists
# =========================
def ensure_vector_store():

    chunks = load_chunks()
    index = load_faiss_index()
    embeddings = load_embeddings()

    if chunks is not None:

        if index is not None:
            return chunks, index

        if embeddings is not None:
            return chunks, embeddings

    print("Building vector database...")

    VECTORSTORE_DIR.mkdir(exist_ok=True)

    return build_vector_store()


chunks, index = ensure_vector_store()


# =========================
# Retrieve
# =========================
def retrieve(question, k=3):

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    # FAISS Search
    if FAISS_AVAILABLE and hasattr(index, "search"):

        distances, indices = index.search(query_embedding, k)

        results = []

        for i in indices[0]:
            if i != -1:
                results.append(chunks[i])

        return results

    # NumPy Search
    distances = np.linalg.norm(index - query_embedding, axis=1)

    nearest = np.argsort(distances)[:k]

    return [chunks[i] for i in nearest]