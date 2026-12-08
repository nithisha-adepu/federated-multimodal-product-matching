"""
Multimodal Fusion Model.

Each product has up to three signals (modalities): text, image and graph.
Each signal is projected into a shared space, and the projections are
combined into one product vector. Two product vectors, plus the structured
pair features (features/pair_features.py), go into a matching head that
predicts whether the two products match.

Options (all set in config.yaml, see docs/fusion.md):
  fusion.method            "fixed": weighted sum with the config weights
                           "gated": a small network picks the weights per product
  fusion.use_image         False drops the image signal. In Amazon-Google the
                           "image" is CLIP run on the title text, so it repeats
                           the text signal.
  fusion.modality_dropout  While training, hide each signal of a pair with
                           this probability, so the model copes when one is
                           missing or weak.
  models.pair_features     True adds the structured pair features to the head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from features.pair_features import NUM_PAIR_FEATURES

FUSION_METHODS = ("fixed", "gated")


class MultimodalFusionModel(nn.Module):
    """
    Architecture:
        text_emb  → MLP → common_dim ─┐
        image_emb → MLP → common_dim ─┼─→ fixed or gated weighted sum → product vector
        graph_emb → MLP → common_dim ─┘

        [vec_a, vec_b, |vec_a - vec_b|, vec_a * vec_b, pair features] → matching head → logit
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
        fusion_method: str = "fixed",
        use_image: bool = True,
        modality_dropout: float = 0.0,
        num_pair_features: int = 0,
    ):
        super().__init__()
        if fusion_method not in FUSION_METHODS:
            raise ValueError(f"fusion_method must be one of {FUSION_METHODS}, got '{fusion_method}'")

        self.fusion_method = fusion_method
        self.use_image = use_image
        self.modality_dropout = modality_dropout
        self.num_pair_features = num_pair_features

        # Projection heads for each modality
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, common_dim),
            nn.ReLU(),
            nn.Linear(common_dim, common_dim),
        )
        self.graph_proj = nn.Sequential(
            nn.Linear(graph_dim, 64),
            nn.ReLU(),
            nn.Linear(64, common_dim),
        )
        if use_image:
            self.image_proj = nn.Sequential(
                nn.Linear(image_dim, common_dim),
                nn.ReLU(),
                nn.Linear(common_dim, common_dim),
            )

        # Fixed weights, in the same order as the modalities list below
        self.modality_names = ["text", "image", "graph"] if use_image else ["text", "graph"]
        weight_by_name = {"text": text_weight, "image": image_weight, "graph": graph_weight}
        self.register_buffer(
            "fixed_weights",
            torch.tensor([weight_by_name[name] for name in self.modality_names], dtype=torch.float32),
            persistent=False,   # comes from config, so saved models stay loadable
        )

        # Gate: looks at all projections of one product, gives one weight per modality
        num_modalities = len(self.modality_names)
        if fusion_method == "gated":
            self.gate = nn.Linear(common_dim * num_modalities, num_modalities)

        # Matching head: [vec_a, vec_b, |vec_a - vec_b|, vec_a * vec_b, pair features]
        self.matching_head = nn.Sequential(
            nn.Linear(common_dim * 4 + num_pair_features, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    # ─── One product → one vector ─────────────────────────────────────────────

    def project(self, text_emb, image_emb, graph_emb) -> torch.Tensor:
        """Projections stacked as (batch, num_modalities, common_dim), each unit length."""
        projections = [self.text_proj(text_emb)]
        if self.use_image:
            projections.append(self.image_proj(image_emb))
        projections.append(self.graph_proj(graph_emb))
        return F.normalize(torch.stack(projections, dim=1), dim=-1)

    def modality_weights(self, projections: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """
        Weight of each modality for each product, shape (batch, num_modalities).

        `keep` is 1 for a modality that is used and 0 for one that is hidden
        (modality dropout). Hidden modalities get weight 0, and the weights of
        the others are rescaled to add up to 1.
        """
        if self.fusion_method == "gated":
            scores = self.gate(projections.flatten(start_dim=1))
            scores = scores.masked_fill(keep == 0, float("-inf"))
            return torch.softmax(scores, dim=-1)

        weights = self.fixed_weights * keep
        return weights / weights.sum(dim=-1, keepdim=True)

    def project_and_fuse(self, text_emb, image_emb, graph_emb, keep=None) -> torch.Tensor:
        """Product vector (batch, common_dim), unit length."""
        projections = self.project(text_emb, image_emb, graph_emb)
        if keep is None:
            keep = torch.ones(projections.shape[:2], device=projections.device)

        weights = self.modality_weights(projections, keep)
        fused = (weights.unsqueeze(-1) * projections).sum(dim=1)
        return F.normalize(fused, dim=-1)

    def random_keep_mask(self, batch_size: int) -> torch.Tensor:
        """
        Modality dropout: 1 = keep, 0 = hide. At least one modality is always kept.

        The same mask is used for both products of a pair, so a hidden signal
        is hidden on both sides instead of making the pair look different.
        """
        num_modalities = len(self.modality_names)
        keep = (torch.rand(batch_size, num_modalities) >= self.modality_dropout).float()

        # Rows where everything got hidden: keep text, the strongest signal
        nothing_kept = keep.sum(dim=1) == 0
        keep[nothing_kept, 0] = 1.0
        return keep

    # ─── A pair → match logit ─────────────────────────────────────────────────

    def forward(
        self,
        text_a, image_a, graph_a,
        text_b, image_b, graph_b,
        pair_features=None,
    ) -> torch.Tensor:
        """
        Match logit for each pair (a[i], b[i]), shape (batch, 1).

        `pair_features` (batch, num_pair_features) is required when the model
        was built with pair features, and ignored otherwise.
        """
        keep = None
        if self.training and self.modality_dropout > 0:
            keep = self.random_keep_mask(len(text_a)).to(text_a.device)

        vec_a = self.project_and_fuse(text_a, image_a, graph_a, keep)
        vec_b = self.project_and_fuse(text_b, image_b, graph_b, keep)

        parts = [vec_a, vec_b, torch.abs(vec_a - vec_b), vec_a * vec_b]
        if self.num_pair_features > 0:
            if pair_features is None:
                raise ValueError("This model uses pair features; pass pair_features=...")
            parts.append(pair_features)

        return self.matching_head(torch.cat(parts, dim=-1))

    def get_fused_embedding(self, text_emb, image_emb, graph_emb) -> torch.Tensor:
        """Product vector for a single product (inference mode)."""
        return self.project_and_fuse(text_emb, image_emb, graph_emb)


def create_fusion_model(config: dict) -> MultimodalFusionModel:
    """
    Create a fusion model from configuration.

    The options added in version 2 fall back to the old behaviour when they
    are missing from the config (fixed weights, image used, no dropout,
    no pair features).
    """
    fusion = config["fusion"]
    use_pair_features = config["models"].get("pair_features", False)

    return MultimodalFusionModel(
        text_dim=config["models"]["text_encoder"]["embedding_dim"],
        image_dim=config["models"]["image_encoder"]["embedding_dim"],
        graph_dim=config["models"]["graph_encoder"]["feature_dim"],
        common_dim=config["models"]["common_dim"],
        text_weight=fusion["text_weight"],
        image_weight=fusion["image_weight"],
        graph_weight=fusion["graph_weight"],
        fusion_method=fusion.get("method", "fixed"),
        use_image=fusion.get("use_image", True),
        modality_dropout=fusion.get("modality_dropout", 0.0),
        num_pair_features=NUM_PAIR_FEATURES if use_pair_features else 0,
    )
