import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as np_cosine_similarity
from embeddings import encode_text


def recommend_books(query, df, model, embeddings, top_k=10):
    """Compute recommendations using numpy embeddings only.

    `model` may be None if using a remote embedding provider; in that case
    `encode_text` should handle encoding via remote API.
    """
    emb_np = np.array(embeddings)

    query_emb = encode_text(query, model=model)
    query_emb = np.array(query_emb).reshape(1, -1)

    scores_np = np_cosine_similarity(query_emb, emb_np)[0]
    top_idx = np.argsort(-scores_np)[:top_k]

    results = []
    for idx in top_idx:
        sim_value = float(scores_np[idx])
        results.append({
            "title": df.iloc[idx]["Title"],
            "genre": df.iloc[idx]["Category"],
            "description": df.iloc[idx]["Book_Description"],
            "similarity": sim_value
        })

    return results