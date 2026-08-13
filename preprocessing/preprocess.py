"""
Preprocessing module for Federated Multimodal Product Matching.

Handles downloading, loading, normalizing, and splitting the Amazon-Google
Products dataset (DeepMatcher format) into a unified internal schema.
"""

import os
import re
import zipfile
import requests
import pandas as pd
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, Tuple, Optional


def load_config(config_path: str = "config.yaml") -> dict:
    """Load project configuration from YAML file."""
    # Try multiple paths to find config
    search_paths = [
        config_path,
        os.path.join(os.path.dirname(__file__), "..", "config.yaml"),
    ]
    for p in search_paths:
        if os.path.exists(p):
            with open(p, "r") as f:
                return yaml.safe_load(f)
    raise FileNotFoundError(f"Config file not found. Searched: {search_paths}")


def download_dataset(config: dict, force: bool = False) -> str:
    """
    Download the Amazon-Google Products dataset from DeepMatcher.
    Returns the path to the extracted directory.
    """
    raw_dir = config["dataset"]["raw_dir"]
    url = config["dataset"]["download_url"]
    os.makedirs(raw_dir, exist_ok=True)

    zip_path = os.path.join(raw_dir, "amazon_google_exp_data.zip")
    extract_dir = os.path.join(raw_dir, "amazon_google")

    # Skip if already extracted
    if os.path.exists(extract_dir) and not force:
        print(f"[INFO] Dataset already extracted at {extract_dir}")
        return extract_dir

    # Download
    if not os.path.exists(zip_path) or force:
        print(f"[INFO] Downloading dataset from {url}...")
        response = requests.get(url, stream=True, timeout=120)
        response.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"[INFO] Downloaded to {zip_path}")

    # Extract
    print(f"[INFO] Extracting to {extract_dir}...")
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    print(f"[INFO] Extraction complete.")

    return extract_dir


def find_csv_files(extract_dir: str) -> Dict[str, str]:
    """
    Find the CSV files in the extracted dataset directory.
    DeepMatcher format typically has: tableA.csv, tableB.csv, train.csv, valid.csv, test.csv
    """
    csv_files = {}
    for root, dirs, files in os.walk(extract_dir):
        for f in files:
            if f.endswith(".csv"):
                key = f.replace(".csv", "")
                csv_files[key] = os.path.join(root, f)

    expected = ["tableA", "tableB", "train", "valid", "test"]
    for name in expected:
        if name not in csv_files:
            print(f"[WARNING] Expected file {name}.csv not found in {extract_dir}")

    return csv_files


def normalize_text(text: str) -> str:
    """Normalize text: lowercase, remove extra whitespace, strip."""
    if pd.isna(text) or text is None:
        return ""
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)  # collapse whitespace
    text = re.sub(r"[^\w\s.,;:!?'\"-]", "", text)  # remove unusual chars
    return text


def extract_brand(title: str, manufacturer: str) -> str:
    """Extract brand from manufacturer field or first word of title."""
    if manufacturer and not pd.isna(manufacturer) and str(manufacturer).strip():
        return normalize_text(str(manufacturer))
    # Fallback: first word of title as rough brand proxy
    if title and not pd.isna(title):
        words = str(title).strip().split()
        if words:
            return normalize_text(words[0])
    return ""


def extract_category_from_title(title: str) -> str:
    """
    Extract a rough category from the product title using keyword heuristics.
    This is a best-effort approach since the dataset has no explicit category field.
    """
    if pd.isna(title) or not title:
        return "other"

    title_lower = str(title).lower()

    # Category keyword mappings
    categories = {
        "software": ["software", "windows", "office", "antivirus", "adobe", "microsoft office"],
        "electronics": ["mp3", "player", "headphone", "speaker", "radio", "bluetooth", "usb", "cable", "adapter"],
        "computer_hardware": ["hard drive", "memory", "ram", "ssd", "processor", "cpu", "gpu", "motherboard", "keyboard", "mouse"],
        "camera": ["camera", "lens", "tripod", "flash", "canon", "nikon"],
        "gaming": ["game", "xbox", "playstation", "nintendo", "controller", "console"],
        "networking": ["router", "modem", "switch", "wifi", "wireless", "network"],
        "storage": ["flash drive", "thumb drive", "sd card", "storage"],
        "printer": ["printer", "ink", "toner", "cartridge", "scanner"],
        "phone": ["phone", "cellular", "mobile", "case", "charger"],
        "audio": ["headset", "earphone", "microphone", "audio", "sound"],
        "video": ["monitor", "display", "tv", "television", "projector", "hdmi"],
    }

    for cat, keywords in categories.items():
        for kw in keywords:
            if kw in title_lower:
                return cat

    return "other"


def load_and_normalize(config: dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load dataset and normalize into internal schema.

    Returns:
        products_df: All products with normalized fields
        pairs_df: All labeled pairs (train + valid + test) with split column
        platform_assignments: Mapping of product_id to platform
    """
    extract_dir = download_dataset(config)
    csv_files = find_csv_files(extract_dir)

    # Load product tables
    table_a = pd.read_csv(csv_files["tableA"])
    table_b = pd.read_csv(csv_files["tableB"])

    print(f"[INFO] Table A (Amazon): {len(table_a)} products, columns: {list(table_a.columns)}")
    print(f"[INFO] Table B (Google): {len(table_b)} products, columns: {list(table_b.columns)}")

    # --- Normalize Table A (Amazon) ---
    products_a = pd.DataFrame({
        "product_id": "amazon_" + table_a["id"].astype(str),
        "original_id": table_a["id"].astype(str),
        "platform": "amazon",
        "title": table_a["title"].apply(normalize_text),
        "description": table_a["description"].apply(normalize_text) if "description" in table_a.columns else "",
        "brand": table_a.apply(
            lambda row: extract_brand(row.get("title", ""), row.get("manufacturer", "")),
            axis=1
        ),
        "category": table_a["title"].apply(extract_category_from_title) if "title" in table_a.columns else "other",
        "price": table_a["price"] if "price" in table_a.columns else np.nan,
        "seller": "amazon",
        "image_path": "",  # No images in this dataset
    })

    # --- Normalize Table B (Google) ---
    # Split Google into two platforms to simulate 3 clients
    mid = len(table_b) // 2
    platforms_b = ["google_1"] * mid + ["google_2"] * (len(table_b) - mid)

    products_b = pd.DataFrame({
        "product_id": "google_" + table_b["id"].astype(str),
        "original_id": table_b["id"].astype(str),
        "platform": platforms_b,
        "title": table_b["title"].apply(normalize_text),
        "description": table_b["description"].apply(normalize_text) if "description" in table_b.columns else "",
        "brand": table_b.apply(
            lambda row: extract_brand(row.get("title", ""), row.get("manufacturer", "")),
            axis=1
        ),
        "category": table_b["title"].apply(extract_category_from_title) if "title" in table_b.columns else "other",
        "price": table_b["price"] if "price" in table_b.columns else np.nan,
        "seller": table_b["platform"].apply(normalize_text) if "platform" in table_b.columns else "google",
        "image_path": "",  # No images in this dataset
    })

    # Combine all products
    products_df = pd.concat([products_a, products_b], ignore_index=True)
    print(f"[INFO] Total products: {len(products_df)}")
    print(f"[INFO] Platform distribution:\n{products_df['platform'].value_counts().to_string()}")

    # --- Load and normalize pairs ---
    pairs_list = []
    for split_name in ["train", "valid", "test"]:
        if split_name in csv_files:
            split_df = pd.read_csv(csv_files[split_name])
            # DeepMatcher format: ltable_id, rtable_id, label
            # The column names may vary; try common patterns
            id_cols_left = [c for c in split_df.columns if "ltable" in c.lower() and "id" in c.lower()]
            id_cols_right = [c for c in split_df.columns if "rtable" in c.lower() and "id" in c.lower()]

            if id_cols_left and id_cols_right:
                left_col = id_cols_left[0]
                right_col = id_cols_right[0]
            else:
                # Fallback: assume first two columns are IDs
                left_col = split_df.columns[0]
                right_col = split_df.columns[1]

            label_col = "label" if "label" in split_df.columns else split_df.columns[-1]

            pair_df = pd.DataFrame({
                "product_id_left": "amazon_" + split_df[left_col].astype(str),
                "product_id_right": "google_" + split_df[right_col].astype(str),
                "label": split_df[label_col].astype(int),
                "split": split_name,
            })
            pairs_list.append(pair_df)

    pairs_df = pd.concat(pairs_list, ignore_index=True)
    print(f"[INFO] Total pairs: {len(pairs_df)}")
    print(f"[INFO] Label distribution:\n{pairs_df['label'].value_counts().to_string()}")
    print(f"[INFO] Split distribution:\n{pairs_df['split'].value_counts().to_string()}")

    return products_df, pairs_df


def save_processed(products_df: pd.DataFrame, pairs_df: pd.DataFrame, config: dict):
    """Save processed data to disk."""
    processed_dir = config["dataset"]["processed_dir"]
    os.makedirs(processed_dir, exist_ok=True)

    products_path = os.path.join(processed_dir, "products.csv")
    pairs_path = os.path.join(processed_dir, "pairs.csv")

    products_df.to_csv(products_path, index=False)
    pairs_df.to_csv(pairs_path, index=False)

    print(f"[INFO] Saved products to {products_path}")
    print(f"[INFO] Saved pairs to {pairs_path}")


def load_processed(config: dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load previously processed data from disk."""
    processed_dir = config["dataset"]["processed_dir"]
    products_path = os.path.join(processed_dir, "products.csv")
    pairs_path = os.path.join(processed_dir, "pairs.csv")

    if not os.path.exists(products_path) or not os.path.exists(pairs_path):
        raise FileNotFoundError(
            f"Processed data not found at {processed_dir}. "
            "Run 'python scripts/prepare_data.py' first."
        )

    products_df = pd.read_csv(products_path)
    pairs_df = pd.read_csv(pairs_path)
    return products_df, pairs_df


def preprocess_pipeline(config: Optional[dict] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the full preprocessing pipeline:
    1. Download dataset
    2. Load and normalize
    3. Save processed data
    """
    if config is None:
        config = load_config()

    products_df, pairs_df = load_and_normalize(config)
    save_processed(products_df, pairs_df, config)
    return products_df, pairs_df


if __name__ == "__main__":
    config = load_config()
    preprocess_pipeline(config)
