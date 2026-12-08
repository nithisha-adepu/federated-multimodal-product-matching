import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.preprocess import load_config, load_processed
from preprocessing.alignment import build_index, load_all_embeddings, pairs_to_indices
from preprocessing.ownership import add_ownership, ownership_summary, store_names
from federated.client import FederatedClient
from federated.server import FederatedServer
from evaluation.metrics import evaluate_model_predictions


def main():
    print("=" * 60)
    print("Step 3: Federated Training")
    print("=" * 60)

    config = load_config()
    products_df, pairs_df = load_processed(config)

    # Load embeddings (row order verified against products.csv)
    embeddings = load_all_embeddings(config, products_df)
    text_emb = embeddings["text"]
    image_emb = embeddings["image"]
    graph_emb = embeddings["graph"]

    print(
        f"Loaded embeddings: "
        f"text={text_emb.shape}, "
        f"image={image_emb.shape}, "
        f"graph={graph_emb.shape}"
    )

    # ---------------------------------------------------------
    # Convert train / valid pairs to embedding indices
    # ---------------------------------------------------------

    pid_to_idx = build_index(products_df)

    valid_left, valid_right, valid_labels = pairs_to_indices(pairs_df, pid_to_idx, split="valid")
    print(f"\nUsable validation pairs: {len(valid_labels)}")

    # ---------------------------------------------------------
    # PARTITION DATA BY OWNER
    # Amazon = shared reference catalog, Google = private stores.
    # Each store trains only on the pairs it owns.
    # ---------------------------------------------------------

    num_stores = config["federated"]["num_clients"]
    strategy = config["federated"].get("partition", "contiguous")
    products_df, pairs_df = add_ownership(products_df, pairs_df, num_stores, strategy)

    print(f"\nData ownership (partition = {strategy}):")
    print(ownership_summary(products_df, pairs_df).to_string(index=False))

    # ---------------------------------------------------------
    # Create server and one client per store
    # ---------------------------------------------------------

    server = FederatedServer(config)

    for store in store_names(products_df):
        store_pairs = pairs_df[pairs_df["owner"] == store]
        train_left, train_right, train_labels = pairs_to_indices(
            store_pairs, pid_to_idx, split="train", strict=True
        )

        client = FederatedClient(
            client_id=store,
            platform=store,
            text_embeddings=text_emb,
            image_embeddings=image_emb,
            graph_embeddings=graph_emb,
            pair_indices_left=train_left,
            pair_indices_right=train_right,
            pair_labels=train_labels,
            learning_rate=config["federated"]["learning_rate"],
            batch_size=config["federated"]["batch_size"],
        )
        server.register_client(client)

    # ---------------------------------------------------------
    # Validation callback
    # ---------------------------------------------------------

    def validation_fn(model, round_num):

        metrics = evaluate_model_predictions(
            model,
            text_emb,
            image_emb,
            graph_emb,
            valid_left,
            valid_right,
            valid_labels,
        )

        return metrics

    # ---------------------------------------------------------
    # FEDERATED TRAINING
    # ---------------------------------------------------------

    history = server.run_federated_training(
        validation_fn=validation_fn
    )

    # ---------------------------------------------------------
    # SAVE MODEL
    # ---------------------------------------------------------

    models_dir = config["artifacts"]["models_dir"]
    results_dir = config["artifacts"]["results_dir"]

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    model_path = os.path.join(
        models_dir,
        "global_fusion_model.pt"
    )

    history_path = os.path.join(
        results_dir,
        "training_history.json"
    )

    server.save_model(model_path)
    server.save_history(history_path)

    print("\n" + "=" * 60)
    print("Federated training complete!")
    print("=" * 60)

    print(f"Model: {model_path}")
    print(f"History: {history_path}")


if __name__ == "__main__":
    main()