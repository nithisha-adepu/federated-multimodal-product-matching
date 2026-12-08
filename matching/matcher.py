"""
Product Matching Engine.

Provides similarity computation across modalities and match prediction
using cosine similarity and the trained fusion model.
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def cosine_similarity_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between rows of two matrices.

    Args:
        a: (n, dim)
        b: (n, dim)

    Returns:
        (n,) array of similarities
    """
    norm_a = np.linalg.norm(a, axis=1, keepdims=True)
    norm_b = np.linalg.norm(b, axis=1, keepdims=True)
    norm_a = np.where(norm_a == 0, 1, norm_a)
    norm_b = np.where(norm_b == 0, 1, norm_b)
    a_normalized = a / norm_a
    b_normalized = b / norm_b
    return np.sum(a_normalized * b_normalized, axis=1)


class ProductMatcher:
    """
    Matches products across platforms using multimodal similarity.

    Computes per-modality and overall similarity scores,
    and makes match/no-match predictions.
    """

    def __init__(
        self,
        text_embeddings: np.ndarray,
        image_embeddings: np.ndarray,
        graph_embeddings: np.ndarray,
        text_weight: float = 0.5,
        image_weight: float = 0.3,
        graph_weight: float = 0.2,
        threshold: float = 0.80,
        fusion_model=None,
    ):
        """
        Args:
            text_embeddings: (n_products, text_dim)
            image_embeddings: (n_products, image_dim)
            graph_embeddings: (n_products, graph_dim)
            text_weight: Weight for text similarity
            image_weight: Weight for image similarity
            graph_weight: Weight for graph similarity
            threshold: Match/no-match threshold
            fusion_model: Optional trained fusion model for neural matching
        """
        self.text_embeddings = text_embeddings
        self.image_embeddings = image_embeddings
        self.graph_embeddings = graph_embeddings
        self.text_weight = text_weight
        self.image_weight = image_weight
        self.graph_weight = graph_weight
        self.threshold = threshold
        self.fusion_model = fusion_model

    def compute_similarity(self, idx_a: int, idx_b: int) -> Dict[str, float]:
        """
        Compute per-modality and overall similarity between two products.

        Args:
            idx_a: Index of product A in the embeddings arrays
            idx_b: Index of product B in the embeddings arrays

        Returns:
            Dict with text_similarity, image_similarity, graph_similarity,
            overall_similarity, match, confidence
        """
        text_sim = cosine_similarity(
            self.text_embeddings[idx_a], self.text_embeddings[idx_b]
        )
        image_sim = cosine_similarity(
            self.image_embeddings[idx_a], self.image_embeddings[idx_b]
        )
        graph_sim = cosine_similarity(
            self.graph_embeddings[idx_a], self.graph_embeddings[idx_b]
        )

        overall_sim = (
            self.text_weight * text_sim
            + self.image_weight * image_sim
            + self.graph_weight * graph_sim
        )

        match = overall_sim >= self.threshold
        confidence = overall_sim

        return {
            "text_similarity": round(text_sim, 4),
            "image_similarity": round(image_sim, 4),
            "graph_similarity": round(graph_sim, 4),
            "overall_similarity": round(overall_sim, 4),
            "match": bool(match),
            "confidence": round(confidence * 100, 2),
        }

    def compute_similarity_batch(
        self, indices_a: np.ndarray, indices_b: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Compute similarities for a batch of pairs.

        Args:
            indices_a: Array of left product indices
            indices_b: Array of right product indices

        Returns:
            Dict of arrays for each similarity type
        """
        text_sims = cosine_similarity_batch(
            self.text_embeddings[indices_a], self.text_embeddings[indices_b]
        )
        image_sims = cosine_similarity_batch(
            self.image_embeddings[indices_a], self.image_embeddings[indices_b]
        )
        graph_sims = cosine_similarity_batch(
            self.graph_embeddings[indices_a], self.graph_embeddings[indices_b]
        )

        overall_sims = (
            self.text_weight * text_sims
            + self.image_weight * image_sims
            + self.graph_weight * graph_sims
        )

        return {
            "text_similarity": text_sims,
            "image_similarity": image_sims,
            "graph_similarity": graph_sims,
            "overall_similarity": overall_sims,
            "match": overall_sims >= self.threshold,
            "confidence": overall_sims * 100,
        }

    def find_top_matches(
        self,
        query_idx: int,
        candidate_indices: np.ndarray,
        top_k: int = 10,
    ) -> List[Dict]:
        """
        Find the top-K matching products for a query product.

        Args:
            query_idx: Index of the query product
            candidate_indices: Array of candidate product indices
            top_k: Number of top matches to return

        Returns:
            List of dicts with match info, sorted by overall_similarity descending
        """
        results = []
        for cand_idx in candidate_indices:
            if cand_idx == query_idx:
                continue
            sim = self.compute_similarity(query_idx, int(cand_idx))
            sim["candidate_index"] = int(cand_idx)
            results.append(sim)

        # Sort by overall similarity descending
        results.sort(key=lambda x: x["overall_similarity"], reverse=True)
        return results[:top_k]

    def predict_with_model(
        self, idx_a: int, idx_b: int
    ) -> Optional[float]:
        """
        Use the trained fusion model to predict match probability.

        Returns None if no model is loaded.
        """
        if self.fusion_model is None:
            return None

        self.fusion_model.eval()
        with torch.no_grad():
            text_a = torch.tensor(self.text_embeddings[idx_a]).unsqueeze(0)
            image_a = torch.tensor(self.image_embeddings[idx_a]).unsqueeze(0)
            graph_a = torch.tensor(self.graph_embeddings[idx_a]).unsqueeze(0)
            text_b = torch.tensor(self.text_embeddings[idx_b]).unsqueeze(0)
            image_b = torch.tensor(self.image_embeddings[idx_b]).unsqueeze(0)
            graph_b = torch.tensor(self.graph_embeddings[idx_b]).unsqueeze(0)

            logits = self.fusion_model(text_a, image_a, graph_a, text_b, image_b, graph_b)
            prob = torch.sigmoid(logits).item()

        return prob
