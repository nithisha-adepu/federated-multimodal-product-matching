import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.preprocess import load_config, load_processed
from federated.client import FederatedClient
from federated.server import FederatedServer
from evaluation.metrics import evaluate_model_predictions


def main():
    print("=" * 60)
    print("Step 3: Federated Training")
    print("=" * 60)

    config = load_config()
    products_df, pairs_df = load_processed(config)

    # Load embeddings
    emb_dir = config["artifacts"]["embeddings_dir"]

    text_emb = np.load(
        os.path.join(emb_dir, "text_embeddings.npy")
    )
    image_emb = np.load(
        os.path.join(emb_dir, "image_embeddings.npy")
    )
    graph_emb = np.load(
        os.path.join(emb_dir, "graph_embeddings.npy")
    )

    print(
        f"Loaded embeddings: "
        f"text={text_emb.shape}, "
        f"image={image_emb.shape}, "
        f"graph={graph_emb.shape}"
    )

    # Product ID -> embedding index
    pid_to_idx = {
        pid: idx
        for idx, pid in enumerate(products_df["product_id"])
    }

    # ---------------------------------------------------------
    # TRAIN / VALID / TEST
    # ---------------------------------------------------------

    train_pairs = pairs_df[pairs_df["split"] == "train"].copy()
    valid_pairs = pairs_df[pairs_df["split"] == "valid"].copy()

    print(f"\nTrain pairs: {len(train_pairs)}")
    print(f"Valid pairs: {len(valid_pairs)}")

    # ---------------------------------------------------------
    # Convert training pairs to embedding indices
    # ---------------------------------------------------------

    train_left = []
    train_right = []
    train_labels = []

    for _, row in train_pairs.iterrows():
        left = row["product_id_left"]
        right = row["product_id_right"]

        if left in pid_to_idx and right in pid_to_idx:
            train_left.append(pid_to_idx[left])
            train_right.append(pid_to_idx[right])
            train_labels.append(row["label"])

    train_left = np.array(train_left, dtype=np.int64)
    train_right = np.array(train_right, dtype=np.int64)
    train_labels = np.array(train_labels, dtype=np.float32)

    print(f"Usable training pairs: {len(train_labels)}")
    print(f"Positive: {int(train_labels.sum())}")
    print(f"Negative: {int((train_labels == 0).sum())}")

    # ---------------------------------------------------------
    # Convert validation pairs
    # ---------------------------------------------------------

    valid_left = []
    valid_right = []
    valid_labels_list = []

    for _, row in valid_pairs.iterrows():
        left = row["product_id_left"]
        right = row["product_id_right"]

        if left in pid_to_idx and right in pid_to_idx:
            valid_left.append(pid_to_idx[left])
            valid_right.append(pid_to_idx[right])
            valid_labels_list.append(row["label"])

    valid_left = np.array(valid_left, dtype=np.int64)
    valid_right = np.array(valid_right, dtype=np.int64)
    valid_labels = np.array(valid_labels_list, dtype=np.float32)

    # ---------------------------------------------------------
    # RANDOMLY PARTITION TRAINING DATA ACROSS CLIENTS
    # ---------------------------------------------------------

    num_clients = config["federated"]["num_clients"]

    rng = np.random.default_rng(42)

    shuffled_indices = np.arange(len(train_labels))
    rng.shuffle(shuffled_indices)

    client_splits = np.array_split(
        shuffled_indices,
        num_clients
    )

    print("\nFederated client distribution:")

    # ---------------------------------------------------------
    # Create server
    # ---------------------------------------------------------

    server = FederatedServer(config)

    # ---------------------------------------------------------
    # Create clients
    # ---------------------------------------------------------

    for client_num, indices in enumerate(client_splits, start=1):

        client = FederatedClient(
            client_id=f"client_{client_num}",
            platform=f"distributed_platform_{client_num}",
            text_embeddings=text_emb,
            image_embeddings=image_emb,
            graph_embeddings=graph_emb,
            pair_indices_left=train_left[indices],
            pair_indices_right=train_right[indices],
            pair_labels=train_labels[indices],
            learning_rate=config["federated"]["learning_rate"],
            batch_size=config["federated"]["batch_size"],
        )

        server.register_client(client)

        print(
            f"  Client {client_num}: "
            f"{len(indices)} training pairs"
        )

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