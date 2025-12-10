import os
import pickle
import numpy as np


def load_sbert_and_embeddings(df, embedding_path="embeddings_books.pkl"):
    """Load SBERT model lazily and produce numpy embeddings.

    This function avoids importing `sentence_transformers` at module import
    time to prevent pulling in `torch` before the user intends to use it.
    It always returns numpy arrays (convert_to_tensor=False).
    """
    print("\n⏳ Chargement du modèle SentenceTransformer (lazy import)...")
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise RuntimeError(
            "Could not import sentence_transformers. If you don't want to install it, "
            "set up a remote embedding provider (e.g., GEMINI_API_KEY) or install the package. "
            f"Original error: {e}"
        )

    model = SentenceTransformer("all-MiniLM-L6-v2")

    if os.path.exists(embedding_path):
        print("📦 Chargement des embeddings depuis le fichier...")
        embeddings = pickle.load(open(embedding_path, "rb"))
    else:
        print("⚙️ Génération des embeddings SBERT (une seule fois, numpy output)...")
        embeddings = model.encode(
            df["text_full"].tolist(),
            convert_to_tensor=False,
            show_progress_bar=True
        )
        embeddings = np.array(embeddings)
        pickle.dump(embeddings, open(embedding_path, "wb"))
        print("💾 Embeddings enregistrés.")

    return model, embeddings


def encode_text(texts, model=None):
    """Encode text(s) using local SBERT model and return numpy array.

    `model` must be a SentenceTransformer instance (if None, lazy import will be attempted).
    """
    if isinstance(texts, str):
        texts = [texts]

    if model is None:
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as e:
            raise RuntimeError("Local SentenceTransformer not available: " + str(e))
        model = SentenceTransformer("all-MiniLM-L6-v2")

    emb = model.encode(texts, convert_to_tensor=False, show_progress_bar=False)
    return np.array(emb)