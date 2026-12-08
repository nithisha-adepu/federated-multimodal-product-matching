"""
Product Graph module.

Builds a product relationship graph using NetworkX and extracts
graph-derived features for each product. Relationships include:
- Product ↔ Brand
- Product ↔ Category
- Product ↔ Price bucket
- Product ↔ Seller
"""

import os
import numpy as np
import pandas as pd
import networkx as nx
from typing import Dict, List, Tuple
from collections import defaultdict

from preprocessing.alignment import is_cache_valid, load_embeddings, save_embeddings


class ProductGraph:
    """Constructs and manages a product relationship graph."""

    def __init__(self):
        self.graph = nx.Graph()
        self.product_nodes = set()
        self.brand_nodes = set()
        self.category_nodes = set()
        self.seller_nodes = set()

    def build_from_products(self, products_df: pd.DataFrame):
        """
        Build the product graph from a DataFrame of products.

        Creates nodes for products and attribute values (brand, category, seller),
        and edges connecting products to their attributes.
        """
        print(f"[INFO] Building product graph for {len(products_df)} products...")

        for _, row in products_df.iterrows():
            pid = row["product_id"]
            self.graph.add_node(pid, node_type="product", platform=row.get("platform", ""))
            self.product_nodes.add(pid)

            # Brand edges
            brand = row.get("brand", "")
            if brand and not pd.isna(brand) and str(brand).strip():
                brand_node = f"brand:{brand}"
                self.graph.add_node(brand_node, node_type="brand")
                self.graph.add_edge(pid, brand_node, edge_type="has_brand")
                self.brand_nodes.add(brand_node)

            # Category edges
            category = row.get("category", "")
            if category and not pd.isna(category) and str(category).strip():
                cat_node = f"category:{category}"
                self.graph.add_node(cat_node, node_type="category")
                self.graph.add_edge(pid, cat_node, edge_type="has_category")
                self.category_nodes.add(cat_node)

            # Seller edges
            seller = row.get("seller", "")
            if seller and not pd.isna(seller) and str(seller).strip():
                seller_node = f"seller:{seller}"
                self.graph.add_node(seller_node, node_type="seller")
                self.graph.add_edge(pid, seller_node, edge_type="has_seller")
                self.seller_nodes.add(seller_node)

            # Price bucket edges (group prices into buckets)
            price = row.get("price", None)
            if price and not pd.isna(price):
                try:
                    price_val = float(str(price).replace("$", "").replace(",", "").strip())
                    bucket = self._price_bucket(price_val)
                    bucket_node = f"price:{bucket}"
                    self.graph.add_node(bucket_node, node_type="price_bucket")
                    self.graph.add_edge(pid, bucket_node, edge_type="in_price_range")
                except (ValueError, TypeError):
                    pass

        print(f"[INFO] Graph built: {self.graph.number_of_nodes()} nodes, "
              f"{self.graph.number_of_edges()} edges")
        print(f"[INFO]   Products: {len(self.product_nodes)}, "
              f"Brands: {len(self.brand_nodes)}, "
              f"Categories: {len(self.category_nodes)}, "
              f"Sellers: {len(self.seller_nodes)}")

    def _price_bucket(self, price: float) -> str:
        """Assign a price to a bucket."""
        if price < 10:
            return "under_10"
        elif price < 25:
            return "10_25"
        elif price < 50:
            return "25_50"
        elif price < 100:
            return "50_100"
        elif price < 250:
            return "100_250"
        elif price < 500:
            return "250_500"
        else:
            return "over_500"

    def get_product_features(self, product_id: str) -> np.ndarray:
        """
        Extract graph-derived features for a single product.

        Features (8-dimensional):
        [0] degree: total number of connections
        [1] brand_neighbors: number of products sharing same brand
        [2] category_neighbors: number of products sharing same category
        [3] seller_neighbors: number of products sharing same seller
        [4] price_bucket_neighbors: number of products in same price bucket
        [5] cross_platform_connections: connections to products on other platforms
        [6] clustering_coefficient: local clustering coefficient
        [7] normalized_degree: degree normalized by max degree in graph
        """
        features = np.zeros(8, dtype=np.float32)

        if product_id not in self.graph:
            return features

        # [0] Degree
        degree = self.graph.degree(product_id)
        features[0] = degree

        # Get neighbors by type
        neighbors = list(self.graph.neighbors(product_id))
        product_platform = self.graph.nodes[product_id].get("platform", "")

        brand_neighbors = 0
        category_neighbors = 0
        seller_neighbors = 0
        price_neighbors = 0
        cross_platform = 0

        for neighbor in neighbors:
            node_type = self.graph.nodes[neighbor].get("node_type", "")

            if node_type == "brand":
                # Count products that share this brand
                brand_neighbors += sum(
                    1 for n in self.graph.neighbors(neighbor)
                    if n != product_id and n in self.product_nodes
                )
            elif node_type == "category":
                category_neighbors += sum(
                    1 for n in self.graph.neighbors(neighbor)
                    if n != product_id and n in self.product_nodes
                )
            elif node_type == "seller":
                seller_neighbors += sum(
                    1 for n in self.graph.neighbors(neighbor)
                    if n != product_id and n in self.product_nodes
                )
            elif node_type == "price_bucket":
                price_neighbors += sum(
                    1 for n in self.graph.neighbors(neighbor)
                    if n != product_id and n in self.product_nodes
                )

        features[1] = brand_neighbors
        features[2] = category_neighbors
        features[3] = seller_neighbors
        features[4] = price_neighbors

        # [5] Cross-platform connections (products in same brand/category from different platforms)
        for neighbor in neighbors:
            node_type = self.graph.nodes[neighbor].get("node_type", "")
            if node_type in ("brand", "category"):
                for n in self.graph.neighbors(neighbor):
                    if n in self.product_nodes and n != product_id:
                        n_platform = self.graph.nodes[n].get("platform", "")
                        if n_platform != product_platform:
                            cross_platform += 1
        features[5] = cross_platform

        # [6] Clustering coefficient
        try:
            features[6] = nx.clustering(self.graph, product_id)
        except Exception:
            features[6] = 0.0

        # [7] Normalized degree (will be normalized later across all products)
        features[7] = degree

        return features

    def get_all_product_features(self, products_df: pd.DataFrame) -> np.ndarray:
        """
        Extract graph features for all products.

        Returns:
            numpy array of shape (n_products, 8)
        """
        print(f"[INFO] Extracting graph features for {len(products_df)} products...")
        features = []
        for pid in products_df["product_id"]:
            features.append(self.get_product_features(pid))

        features = np.array(features, dtype=np.float32)

        # Normalize features to [0, 1] range
        for col in range(features.shape[1]):
            col_max = features[:, col].max()
            if col_max > 0:
                features[:, col] = features[:, col] / col_max

        print(f"[INFO] Graph features shape: {features.shape}")
        return features

    def get_neighborhood_overlap(self, pid_a: str, pid_b: str) -> float:
        """
        Calculate neighborhood overlap (Jaccard similarity) between two products.
        Considers shared brands, categories, sellers, and price buckets.
        """
        if pid_a not in self.graph or pid_b not in self.graph:
            return 0.0

        neighbors_a = set(self.graph.neighbors(pid_a))
        neighbors_b = set(self.graph.neighbors(pid_b))

        # Filter to only attribute nodes (not products)
        attr_a = {n for n in neighbors_a if n not in self.product_nodes}
        attr_b = {n for n in neighbors_b if n not in self.product_nodes}

        if not attr_a and not attr_b:
            return 0.0

        intersection = attr_a & attr_b
        union = attr_a | attr_b

        return len(intersection) / len(union) if union else 0.0

    def get_subgraph_for_visualization(self, center_pid: str, depth: int = 2, max_nodes: int = 50) -> nx.Graph:
        """
        Get a small subgraph around a product for visualization.

        Args:
            center_pid: Product ID to center the subgraph on
            depth: Number of hops from center
            max_nodes: Maximum number of nodes to include

        Returns:
            NetworkX subgraph
        """
        if center_pid not in self.graph:
            return nx.Graph()

        # BFS to get nearby nodes
        visited = set()
        queue = [(center_pid, 0)]
        visited.add(center_pid)

        while queue and len(visited) < max_nodes:
            node, d = queue.pop(0)
            if d < depth:
                for neighbor in self.graph.neighbors(node):
                    if neighbor not in visited and len(visited) < max_nodes:
                        visited.add(neighbor)
                        queue.append((neighbor, d + 1))

        return self.graph.subgraph(visited).copy()


def generate_graph_embeddings(
    products_df: pd.DataFrame,
    config: dict,
    force: bool = False,
) -> np.ndarray:
    """
    Generate and cache graph-derived features for all products.

    Args:
        products_df: DataFrame with product data
        config: Project configuration dict
        force: If True, regenerate even if cache exists

    Returns:
        numpy array of graph features (n_products, feature_dim)
    """
    cache_dir = config["artifacts"]["embeddings_dir"]

    # Reuse the cache only if its stored product IDs match products_df
    if not force and is_cache_valid(cache_dir, "graph", products_df):
        print(f"[INFO] Loading cached graph embeddings from {cache_dir}")
        return load_embeddings(cache_dir, "graph", products_df)

    # Build graph and extract features
    graph = ProductGraph()
    graph.build_from_products(products_df)
    embeddings = graph.get_all_product_features(products_df)

    # Save cache together with the product ID of every row
    save_embeddings(cache_dir, "graph", embeddings, products_df["product_id"])
    print(f"[INFO] Saved graph embeddings to {cache_dir} (shape: {embeddings.shape})")

    return embeddings
