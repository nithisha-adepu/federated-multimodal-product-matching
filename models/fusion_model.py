"""
Multimodal Fusion Model.

Combines text, image, and graph embeddings via linear projections
into a common space, followed by configurable weighted fusion.
Includes a matching head for predicting match probability.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional


class MultimodalFusionModel(nn.Module):
    """
    Fuses text, image, and graph embeddings for product matching.

    Architecture:
        text_emb  → Linear → ReLU → Linear → common_dim ─┐
        image_emb → Linear → ReLU → Linear → common_dim ─┼─→ weighted sum → fused_emb
        graph_emb → Linear → ReLU → Linear → common_dim ─┘
                                                           │
                                                    matching_head
                                                           │
                                                    match probability
    """

    def __init__(
        self,
        text_dim: int = 384,
        image_dim: int = 512,
        graph_dim: int = 8,
        common_dim: int = 128,
        text_weight: float = 0.5,
        image_weight: float = 0.3,
        graph_weight: float = 0.2,
    ):
        super().__init__()

        # Projection heads for each modality
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, common_dim),
            nn.ReLU(),
            nn.Linear(common_dim, common_dim),
        )

        self.image_proj = nn.Sequential(
            nn.Linear(image_dim, common_dim),
            nn.ReLU(),
            nn.Linear(common_dim, common_dim),
        )

        self.graph_proj = nn.Sequential(
            nn.Linear(graph_dim, 64),
            nn.ReLU(),
            nn.Linear(64, common_dim),
        )

        # Matching head: takes concatenated pair embeddings → match probability
        self.matching_head = nn.Sequential(
            nn.Linear(common_dim * 4, 128),  # [emb_a, emb_b, |emb_a - emb_b|, emb_a * emb_b]
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

        # Store fusion weights (configurable)
        self.text_weight = text_weight
        self.image_weight = image_weight
        self.graph_weight = graph_weight

    def project_and_fuse(
        self,
        text_emb: torch.Tensor,
        image_emb: torch.Tensor,
        graph_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Project each modality to common space and fuse with weighted sum.

        Args:
            text_emb: (batch, text_dim)
            image_emb: (batch, image_dim)
            graph_emb: (batch, graph_dim)

        Returns:
            fused embedding: (batch, common_dim)
        """
        text_proj = F.normalize(self.text_proj(text_emb), dim=-1)
        image_proj = F.normalize(self.image_proj(image_emb), dim=-1)
        graph_proj = F.normalize(self.graph_proj(graph_emb), dim=-1)

        fused = (
            self.text_weight * text_proj
            + self.image_weight * image_proj
            + self.graph_weight * graph_proj
        )

        return F.normalize(fused, dim=-1)

    def forward(
        self,
        text_a: torch.Tensor, image_a: torch.Tensor, graph_a: torch.Tensor,
        text_b: torch.Tensor, image_b: torch.Tensor, graph_b: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict match probability for a pair of products.

        Args:
            text_a, image_a, graph_a: Embeddings for product A
            text_b, image_b, graph_b: Embeddings for product B

        Returns:
            Match probability logits (batch, 1)
        """
        emb_a = self.project_and_fuse(text_a, image_a, graph_a)
        emb_b = self.project_and_fuse(text_b, image_b, graph_b)

        # Construct matching features
        diff = torch.abs(emb_a - emb_b)
        product = emb_a * emb_b
        combined = torch.cat([emb_a, emb_b, diff, product], dim=-1)

        logits = self.matching_head(combined)
        return logits

    def get_fused_embedding(
        self,
        text_emb: torch.Tensor,
        image_emb: torch.Tensor,
        graph_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Get fused embedding for a single product (inference mode)."""
        return self.project_and_fuse(text_emb, image_emb, graph_emb)


def create_fusion_model(config: dict) -> MultimodalFusionModel:
    """Create a fusion model from configuration."""
    model = MultimodalFusionModel(
        text_dim=config["models"]["text_encoder"]["embedding_dim"],
        image_dim=config["models"]["image_encoder"]["embedding_dim"],
        graph_dim=config["models"]["graph_encoder"]["feature_dim"],
        common_dim=config["models"]["common_dim"],
        text_weight=config["fusion"]["text_weight"],
        image_weight=config["fusion"]["image_weight"],
        graph_weight=config["fusion"]["graph_weight"],
    )
    return model
