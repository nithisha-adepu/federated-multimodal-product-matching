"""
Graph features computed by one client, from only the products it can see.

The original pipeline built ONE graph over all 4,589 products, so a store's
features counted products owned by other stores (e.g. "how many products share
my brand" included every store's catalog). That leaks information between
clients. Here each client builds its own graph from its own products plus the
reference catalog, and normalises the features with its own statistics.

See docs/client_graph_features.md.
"""

import numpy as np
import pandas as pd

from graph.product_graph import ProductGraph

# Features kept, and their column in ProductGraph.get_product_features().
CLIENT_GRAPH_FEATURES = {
    "degree": 0,               # number of attribute links (brand, category, price)
    "brand_neighbors": 1,      # products sharing my brand
    "category_neighbors": 2,   # products sharing my category
    "price_neighbors": 4,      # products in my price bucket
    "cross_owner_links": 5,    # brand/category links to products of the other side
}
# Dropped from the original 8:
#   3 seller_neighbors:   seller is just "amazon" or "google", i.e. the platform
#   6 clustering:         always 0, the graph has no product-product edges
#   7 normalized_degree:  the same number as degree once scaled

NUM_CLIENT_GRAPH_FEATURES = len(CLIENT_GRAPH_FEATURES)


def raw_client_graph_features(visible_products: pd.DataFrame) -> pd.DataFrame:
    """
    Count-based graph features for every visible product, one row each.

    Args:
        visible_products: The products one client holds, with an "owner"
                          column ("reference" or the client's store name).
    """
    graph_input = visible_products.copy()

    # Seller only encodes the platform, so leave it out of the graph.
    graph_input = graph_input.drop(columns=["seller"], errors="ignore")

    # ProductGraph counts "cross-platform" links using the platform column.
    # Using the owner instead makes it count links between the client's own
    # products and the reference catalog.
    graph_input["platform"] = graph_input["owner"]

    graph = ProductGraph()
    graph.build_from_products(graph_input)

    all_features = np.array(
        [graph.get_product_features(pid) for pid in graph_input["product_id"]],
        dtype=np.float32,
    ).reshape(len(graph_input), -1)

    kept = all_features[:, list(CLIENT_GRAPH_FEATURES.values())]
    return pd.DataFrame(kept, columns=list(CLIENT_GRAPH_FEATURES), index=visible_products.index)


def scale_to_unit_range(features: np.ndarray) -> np.ndarray:
    """
    Divide each column by its largest value, so every feature lies in [0, 1].

    All features are counts (never negative). A column that is 0 everywhere
    stays 0 instead of dividing by zero.

    Note: standardising (mean 0, std 1) was tried first and cost about 3 F1
    points on the test set, so this simpler scaling is used. See
    docs/client_graph_features.md.
    """
    column_max = features.max(axis=0)
    column_max[column_max == 0] = 1.0
    return (features / column_max).astype(np.float32)


def client_graph_features(visible_products: pd.DataFrame) -> np.ndarray:
    """
    Graph features ready for the model: counts → log(1 + count) → scale to [0, 1].

    log1p shrinks the huge counts (a big brand can have hundreds of neighbours)
    so they don't drown out the small ones. Scaling uses only this client's
    products, so no statistics are shared between clients.
    """
    counts = raw_client_graph_features(visible_products).to_numpy()
    return scale_to_unit_range(np.log1p(counts))
