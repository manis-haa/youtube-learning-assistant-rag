"""Embedding model utilities."""

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL


def load_embedding_model():
    """Load the configured sentence-transformer model."""
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_texts(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """Generate embeddings for text chunks."""
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embeddings.astype("float32")
