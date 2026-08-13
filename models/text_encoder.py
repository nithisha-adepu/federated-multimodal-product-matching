"""
Text Encoder module using Sentence Transformers.

Uses the all-MiniLM-L6-v2 model to generate text embeddings for products
by combining title, brand, category, and description fields.
"""

import os
import numpy as np
import pandas as pd
from typing import Optional
from tqdm import tqdm


def construct_text_representation(row: pd.Series) -> str:
    """
    Construct a single text string from product fields.
    Combines title, brand, category, and description where available.
    """
    parts = []
    for field in ["title", "brand", "category", "description"]:
        val = row.get(field, "")
        if val and not pd.isna(val) and str(val).strip():
            parts.append(str(val).strip())
    return " ".join(parts) if parts else "unknown product"


class TextEncoder:
    """Encodes product text into dense embeddings using Sentence Transformers."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize the text encoder.

        Args:
            model_name: HuggingFace model name for sentence-transformers
        """
        from sentence_transformers import SentenceTransformer
        print(f"[INFO] Loading text encoder: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"[INFO] Text embedding dimension: {self.embedding_dim}")

    def encode(self, texts: list, batch_size: int = 64, show_progress: bool = True) -> np.ndarray:
        """
        Encode a list of texts into embeddings.

        Args:
            texts: List of text strings
            batch_size: Batch size for encoding
            show_progress: Whether to show progress bar

        Returns:
            numpy array of shape (n_texts, embedding_dim)
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # L2 normalize
        )
        return np.array(embeddings, dtype=np.float32)

    def encode_products(self, products_df: pd.DataFrame, batch_size: int = 64) -> np.ndarray:
        """
        Encode all products in a DataFrame into text embeddings.

        Args:
            products_df: DataFrame with product columns (title, brand, etc.)
            batch_size: Batch size for encoding

        Returns:
            numpy array of shape (n_products, embedding_dim)
        """
        print(f"[INFO] Constructing text representations for {len(products_df)} products...")
        texts = [construct_text_representation(row) for _, row in products_df.iterrows()]
        print(f"[INFO] Encoding text embeddings...")
        return self.encode(texts, batch_size=batch_size)


def generate_text_embeddings(
    products_df: pd.DataFrame,
    config: dict,
    force: bool = False,
) -> np.ndarray:
    """
    Generate and cache text embeddings for all products.

    Args:
        products_df: DataFrame with product data
        config: Project configuration dict
        force: If True, regenerate even if cache exists

    Returns:
        numpy array of text embeddings
    """
    cache_dir = config["artifacts"]["embeddings_dir"]
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, "text_embeddings.npy")

    # Check cache
    if os.path.exists(cache_path) and not force:
        print(f"[INFO] Loading cached text embeddings from {cache_path}")
        embeddings = np.load(cache_path)
        if len(embeddings) == len(products_df):
            return embeddings
        print(f"[WARNING] Cache size mismatch ({len(embeddings)} vs {len(products_df)}). Regenerating.")

    # Generate
    model_name = config["models"]["text_encoder"]["name"]
    encoder = TextEncoder(model_name)
    embeddings = encoder.encode_products(products_df)

    # Save cache
    np.save(cache_path, embeddings)
    print(f"[INFO] Saved text embeddings to {cache_path} (shape: {embeddings.shape})")

    return embeddings
