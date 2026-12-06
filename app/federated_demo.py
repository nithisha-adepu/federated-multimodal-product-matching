"""
Dashboard page: Federated Demo.

Shows the part of the project that is federated, step by step:
  1. Who holds what: each store sees only its own catalog + the public one.
  2. Train together, live: run FedAvg rounds and inspect what each store
     sends to the server (weights only, no product titles).
  3. Match privately: a store matches one of its own products against the
     public catalog, inside the store, with the shared model.
Logic lives in federated/demo.py. See docs/federated_demo.md.
"""

import pandas as pd
import streamlit as st
import torch

from evaluation.federated_eval import evaluate_on_clients
from federated.demo import match_in_store, privacy_checks, run_one_round
from federated.setup import build_federated_clients
from models.fusion_model import create_fusion_model

DATA_FLOW = """
  store_1 (private)        store_2 (private)        store_3 (private)
  own products + labels    own products + labels    own products + labels
        │  ▲                     │  ▲                     │  ▲
 weights│  │global      weights│  │global      weights│  │global
        ▼  │model               ▼  │model               ▼  │model
  ┌───────────────────────────────────────────────────────────────┐
  │ SERVER: averages the weights (FedAvg). Holds no products,     │
  │ no titles, no labels: only model weights and pair counts.     │
  └───────────────────────────────────────────────────────────────┘
  Shared by everyone: the public Amazon reference catalog
"""


@st.cache_resource
def load_store_clients(_config, _products_df, _pairs_df, _embeddings):
    """One isolated client per store (built once per session)."""
    _, _, clients = build_federated_clients(_config, _products_df, _pairs_df, _embeddings, verbose=False)
    return clients


def untrained_model(config):
    torch.manual_seed(0)
    return create_fusion_model(config)


def validation_pr_auc(model, clients) -> float:
    """PR-AUC on every store's validation pairs (no cutoff needed)."""
    return evaluate_on_clients(model, clients, split="valid")["pr_auc"]


def render(config, products_df, pairs_df, embeddings, scorer):
    st.markdown("## 🔐 Federated Demo")
    st.markdown(
        "Three stores train **one** matching model together. "
        "No store ever sees another store's products, and the server never sees any product at all. "
        "Only model weights travel."
    )
    st.code(DATA_FLOW, language="text")

    clients = load_store_clients(config, products_df, pairs_df, embeddings)

    # ─── 1. Who holds what ──────────────────────────────────────────────────
    st.markdown("### 1. Who holds what")
    columns = st.columns(len(clients) + 1)
    for column, client in zip(columns, clients):
        with column:
            st.markdown(f"#### 🏪 {client.client_id}")
            st.metric("Private products", f"{client.num_own_products:,}")
            st.metric("Training pairs", f"{len(client.pairs['train']):,}")
            with st.expander(f"Only {client.client_id} can see these"):
                own = client.products[client.products["owner"] == client.client_id]
                for title in own["title"].head(5):
                    st.markdown(f"- {str(title).strip()}")
    with columns[-1]:
        st.markdown("#### 🖥️ Server")
        st.metric("Products", "0")
        st.metric("Training pairs", "0")
        st.caption("Holds only the global model.")

    checks = privacy_checks(clients)
    st.dataframe(checks, use_container_width=True, hide_index=True)
    nothing_shared = int(checks[["shared private products", "shared labelled pairs"]].to_numpy().sum()) == 0
    if nothing_shared:
        st.success("✅ No private product or labelled pair is held by two stores (checked live).")
    else:
        st.error("❌ Some private data is held by two stores.")

    # ─── 2. Train together, live ────────────────────────────────────────────
    st.markdown("### 2. Train together, live")
    st.markdown(
        "Each round: the server sends the global model to every store, each store trains on "
        "**its own** pairs, and sends back only its updated weights. The server averages them, "
        "weighted by how many pairs each store has."
    )

    if "demo_model" not in st.session_state:
        st.session_state.demo_model = untrained_model(config)
        st.session_state.demo_history = [
            {"round": 0, "validation PR-AUC": validation_pr_auc(st.session_state.demo_model, clients)}
        ]
        st.session_state.demo_messages = None

    run_col, reset_col = st.columns(2)
    if run_col.button("▶ Run one federated round", type="primary", use_container_width=True):
        with st.spinner("Stores are training locally..."):
            new_weights, messages = run_one_round(
                st.session_state.demo_model, clients,
                learning_rate=config["federated"]["learning_rate"],
                batch_size=config["federated"]["batch_size"],
            )
            st.session_state.demo_model.load_state_dict(new_weights)
            st.session_state.demo_messages = messages
            st.session_state.demo_history.append({
                "round": len(st.session_state.demo_history),
                "validation PR-AUC": validation_pr_auc(st.session_state.demo_model, clients),
            })
    if reset_col.button("↺ Start over from an untrained model", use_container_width=True):
        del st.session_state["demo_model"]
        st.rerun()

    if st.session_state.demo_messages is not None:
        st.markdown(f"**What the server received in round {len(st.session_state.demo_history) - 1}:**")
        st.dataframe(st.session_state.demo_messages, use_container_width=True, hide_index=True)
        st.caption(
            "\"own product titles found in it\" searches the exact bytes each store sent for every one "
            "of its product titles. The update is just numbers."
        )

    history = pd.DataFrame(st.session_state.demo_history)
    st.line_chart(history, x="round", y="validation PR-AUC", height=220)
    st.caption("Validation PR-AUC of the shared model after each round (0.1 ≈ guessing, 1.0 = perfect).")

    # ─── 3. Match privately ─────────────────────────────────────────────────
    st.markdown("### 3. Each store matches its own products, privately")
    st.markdown(
        "A store looks up one of its **private** products in the public catalog. This runs inside the "
        "store with the shared model: the product never leaves the store."
    )

    store_ids = [client.client_id for client in clients]
    store = st.selectbox("Store", store_ids)
    client = clients[store_ids.index(store)]

    own_rows = client.products.index[client.products["owner"] == client.client_id].tolist()
    own_row = st.selectbox(
        f"One of {store}'s private products",
        own_rows,
        format_func=lambda row: f"{client.products.at[row, 'product_id']} | {str(client.products.at[row, 'title']).strip()[:70]}",
    )

    model_choice = st.radio(
        "Shared model to use",
        ["Fully trained model (artifacts/models)", "The model from the live rounds above"],
        horizontal=True,
    )
    if model_choice.startswith("Fully") and scorer is not None:
        model, threshold = scorer.model, scorer.threshold
    else:
        model, threshold = st.session_state.demo_model, 0.5

    if st.button("🔎 Find it in the public catalog", use_container_width=True):
        results = match_in_store(model, client, own_row, top_k=5)
        results["match?"] = ["✅ match" if p >= threshold else "—" for p in results["match probability"]]
        results["match probability"] = results["match probability"].map(lambda p: f"{p:.1%}")
        st.dataframe(results, use_container_width=True, hide_index=True)
        st.caption(
            f"Ran inside {store}: its product + the public catalog + the shared model. "
            f"Cutoff {threshold:.2f}. The server was not involved."
        )

    # ─── Honest limits ──────────────────────────────────────────────────────
    with st.expander("What this demo does not claim"):
        st.markdown(
            "- Stores match their products against the **public** catalog. Matching two stores' "
            "*private* products against each other, without either revealing them, needs secure "
            "computation (for example private set intersection). That is not implemented.\n"
            "- Model weights can leak a little about training data in theory. Secure aggregation "
            "and differential privacy would close that; both are out of scope here.\n"
            "- All stores run on one machine in this prototype; in practice each would be a "
            "separate server and only the weights would cross the network."
        )
