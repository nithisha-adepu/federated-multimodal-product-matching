"""
Image Encoder module using CLIP.

Uses a pretrained CLIP model to generate image embeddings.
For products without images (like in the Amazon-Google dataset),
falls back to using CLIP's text encoder on product titles as a
visual-semantic proxy. This is clearly documented as an approximation.
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
from typing import Optional
from tqdm import tqdm


class ImageEncoder:
    """Encodes product images (or text proxies) into dense embeddings using CLIP."""

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai"):
        """
        Initialize the CLIP image encoder.

        Args:
            model_name: CLIP model architecture name
            pretrained: Pretrained weights to use
        """
        import open_clip

        print(f"[INFO] Loading CLIP model: {model_name} ({pretrained})")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()

        # Get embedding dimension by running a dummy forward pass
        import torch
        with torch.no_grad():
            dummy = self.tokenizer(["test"])
            dummy_emb = self.model.encode_text(dummy)
            self.embedding_dim = dummy_emb.shape[1]
        print(f"[INFO] CLIP embedding dimension: {self.embedding_dim}")

    def encode_images(self, image_paths: list, batch_size: int = 32) -> np.ndarray:
        """
        Encode a list of images into CLIP embeddings.

        Args:
            image_paths: List of image file paths
            batch_size: Batch size for encoding

        Returns:
            numpy array of shape (n_images, embedding_dim)
        """
        import torch

        embeddings = []
        for i in tqdm(range(0, len(image_paths), batch_size), desc="Encoding images"):
            batch_paths = image_paths[i : i + batch_size]
            batch_tensors = []

            for path in batch_paths:
                if path and os.path.exists(str(path)):
                    try:
                        img = Image.open(path).convert("RGB")
                        tensor = self.preprocess(img)
                        batch_tensors.append(tensor)
                    except Exception as e:
                        print(f"[WARNING] Failed to load image {path}: {e}")
                        batch_tensors.append(torch.zeros(3, 224, 224))
                else:
                    # Missing image → zero tensor (will be handled separately)
                    batch_tensors.append(torch.zeros(3, 224, 224))

            batch = torch.stack(batch_tensors)
            with torch.no_grad():
                batch_embeddings = self.model.encode_image(batch)
                batch_embeddings = batch_embeddings / batch_embeddings.norm(dim=-1, keepdim=True)
                embeddings.append(batch_embeddings.cpu().numpy())

        return np.concatenate(embeddings, axis=0).astype(np.float32)

    def encode_texts_as_visual_proxy(self, texts: list, batch_size: int = 64) -> np.ndarray:
        """
        Use CLIP's text encoder as a visual-semantic proxy when images are unavailable.

        This generates embeddings in the same CLIP embedding space as images,
        providing a rough approximation of visual similarity based on textual descriptions.

        NOTE: This is a documented approximation for datasets without images.
        When real images are available, use encode_images() instead.

        Args:
            texts: List of text strings (product titles/descriptions)
            batch_size: Batch size for encoding

        Returns:
            numpy array of shape (n_texts, embedding_dim)
        """
        import torch

        embeddings = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Encoding text→CLIP proxy"):
            batch_texts = texts[i : i + batch_size]
            # Truncate long texts to avoid CLIP tokenizer issues (77 token limit)
            batch_texts = [t[:200] if t else "product" for t in batch_texts]
            tokens = self.tokenizer(batch_texts)
            with torch.no_grad():
                batch_embeddings = self.model.encode_text(tokens)
                batch_embeddings = batch_embeddings / batch_embeddings.norm(dim=-1, keepdim=True)
                embeddings.append(batch_embeddings.cpu().numpy())

        return np.concatenate(embeddings, axis=0).astype(np.float32)


def generate_image_embeddings(
    products_df: pd.DataFrame,
    config: dict,
    force: bool = False,
) -> np.ndarray:
    """
    Generate and cache image embeddings for all products.

    If products have image_path set, uses CLIP image encoder.
    Otherwise, falls back to CLIP text encoder as visual-semantic proxy.

    Args:
        products_df: DataFrame with product data
        config: Project configuration dict
        force: If True, regenerate even if cache exists

    Returns:
        numpy array of image embeddings
    """
    cache_dir = config["artifacts"]["embeddings_dir"]
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, "image_embeddings.npy")

    # Check cache
    if os.path.exists(cache_path) and not force:
        print(f"[INFO] Loading cached image embeddings from {cache_path}")
        embeddings = np.load(cache_path)
        if len(embeddings) == len(products_df):
            return embeddings
        print(f"[WARNING] Cache size mismatch ({len(embeddings)} vs {len(products_df)}). Regenerating.")

    # Initialize encoder
    model_name = config["models"]["image_encoder"]["name"]
    pretrained = config["models"]["image_encoder"]["pretrained"]
    encoder = ImageEncoder(model_name, pretrained)

    # Check if any products have real images
    has_images = products_df["image_path"].notna() & (products_df["image_path"] != "")
    n_with_images = has_images.sum()

    if n_with_images > 0:
        print(f"[INFO] {n_with_images}/{len(products_df)} products have images. Using CLIP image encoder.")
        # For products with images, use image encoder; for others, use text proxy
        image_paths = products_df["image_path"].tolist()
        embeddings = encoder.encode_images(image_paths)

        # For missing images, replace with text proxy
        missing_mask = ~has_images
        if missing_mask.any():
            missing_texts = products_df.loc[missing_mask, "title"].tolist()
            proxy_embeddings = encoder.encode_texts_as_visual_proxy(missing_texts)
            embeddings[missing_mask.values] = proxy_embeddings
    else:
        # No images at all → use text proxy for all (Amazon-Google dataset case)
        print(f"[INFO] No product images found. Using CLIP text encoder as visual-semantic proxy.")
        print(f"[NOTE] This is a documented approximation. See README for details.")
        texts = products_df["title"].fillna("product").tolist()
        embeddings = encoder.encode_texts_as_visual_proxy(texts)

    # Save cache
    np.save(cache_path, embeddings)
    print(f"[INFO] Saved image embeddings to {cache_path} (shape: {embeddings.shape})")

    return embeddings
