import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.preprocess import load_config, load_processed
from preprocessing.alignment import load_all_embeddings
from federated.client import FederatedClient
from federated.server import FederatedServer
from federated.setup import build_federated_clients, client_settings
from evaluation.federated_eval import evaluate_on_clients
from utils.reproducibility import seed_from_config, set_seed, use_utf8_output


def main():
    use_utf8_output()
    print("=" * 60)
    print("Step 3: Federated Training")
    print("=" * 60)

    config = load_config()
    set_seed(seed_from_config(config))   # same config → same model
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
    # PARTITION DATA BY OWNER AND ISOLATE EACH CLIENT
    # Amazon = shared reference catalog, Google = private stores.
    # Each store holds only its own products + the reference catalog,
    # and trains only on the pairs it owns.
    # ---------------------------------------------------------

    products_df, pairs_df, client_data = build_federated_clients(
        config, products_df, pairs_df, embeddings
    )

    # ---------------------------------------------------------
    # Create server and one client per store
    # ---------------------------------------------------------

    server = FederatedServer(config)

    for data in client_data:
        client = FederatedClient.from_client_data(data, **client_settings(config))
        server.register_client(client)

    # ---------------------------------------------------------
    # Validation callback: every client scores its own valid pairs
    # ---------------------------------------------------------

    def validation_fn(model, round_num):
        return evaluate_on_clients(model, client_data, split="valid")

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