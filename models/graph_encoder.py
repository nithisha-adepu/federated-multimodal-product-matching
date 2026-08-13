"""
Graph Encoder module.

A lightweight linear projection encoder for graph-derived features.
Projects graph features into the common embedding dimension for
multimodal fusion.
"""

import torch
import torch.nn as nn
import numpy as np


class GraphEncoder(nn.Module):
    """
    Simple linear projection encoder for graph features.

    Takes graph-derived features (degree, brand neighbors, etc.)
    and projects them into the common embedding space.
    """

    def __init__(self, input_dim: int = 8, output_dim: int = 128):
        """
        Args:
            input_dim: Dimension of input graph features
            output_dim: Dimension of output embeddings (common dimension)
        """
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode graph features into embeddings.

        Args:
            x: Graph features tensor of shape (batch, input_dim)

        Returns:
            Embeddings of shape (batch, output_dim)
        """
        emb = self.encoder(x)
        # L2 normalize
        emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-8)
        return emb
