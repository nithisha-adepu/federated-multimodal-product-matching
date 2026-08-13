"""
Streamlit Dashboard for Federated Multimodal Product Matching.

Six sections:
1. Overview - Project stats and performance
2. Product Matching - Compare two products
3. Search Matches - Find top-K matches for a product
4. Federated Learning - Client stats and training curves
5. Evaluation - Metrics and modality comparison
6. Product Linkage Graph - Interactive graph visualization
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx

from preprocessing.preprocess import load_config, load_processed
from matching.matcher import ProductMatcher, cosine_similarity
from graph.product_graph import ProductGraph

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Federated Multimodal Product Matching",
    page_icon="🔗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main theme */
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #8892b0;
        text-align: center;
        margin-bottom: 2rem;
    }
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        border: 1px solid #2a2a4a;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #64ffda;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #8892b0;
        margin-top: 0.3rem;
    }
    /* Match badge */
    .match-badge {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.1rem;
    }
    .match-yes {
        background: rgba(100, 255, 218, 0.15);
        color: #64ffda;
        border: 1px solid #64ffda;
    }
    .match-no {
        background: rgba(255, 100, 100, 0.15);
        color: #ff6464;
        border: 1px solid #ff6464;
    }
    /* Similarity bar */
    .sim-bar-container {
        margin: 0.5rem 0;
    }
    .sim-bar-label {
        display: flex;
        justify-content: space-between;
        margin-bottom: 0.2rem;
    }
    .sim-bar {
        height: 8px;
        border-radius: 4px;
        background: #2a2a4a;
    }
    .sim-bar-fill {
        height: 100%;
        border-radius: 4px;
        transition: width 0.5s;
    }
    /* Section divider */
    .section-divider {
        border-top: 2px solid #2a2a4a;
        margin: 2rem 0;
    }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a192f 0%, #112240 100%);
    }
</style>
""", unsafe_allow_html=True)


# ─── Data Loading (cached) ───────────────────────────────────────────────────
@st.cache_data
def load_all_data():
    """Load all preprocessed data and embeddings."""
    config = load_config()

    try:
        products_df, pairs_df = load_processed(config)
    except FileNotFoundError:
        st.error("❌ Processed data not found. Run `python scripts/prepare_data.py` first.")
        st.stop()

    emb_dir = config["artifacts"]["embeddings_dir"]
    embeddings = {}

    try:
        embeddings["text"] = np.load(os.path.join(emb_dir, "text_embeddings.npy"))
        embeddings["image"] = np.load(os.path.join(emb_dir, "image_embeddings.npy"))
        embeddings["graph"] = np.load(os.path.join(emb_dir, "graph_embeddings.npy"))
    except FileNotFoundError:
        st.error("❌ Embeddings not found. Run `python scripts/generate_embeddings.py` first.")
        st.stop()

    # Load training history if available
    history = None
    history_path = os.path.join(config["artifacts"]["results_dir"], "training_history.json")
    if os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)

    # Load evaluation results if available
    eval_results = None
    comparison_path = os.path.join(config["artifacts"]["results_dir"], "modality_comparison.csv")
    if os.path.exists(comparison_path):
        eval_results = pd.read_csv(comparison_path)

    neural_metrics = None
    neural_path = os.path.join(config["artifacts"]["results_dir"], "neural_metrics.json")
    if os.path.exists(neural_path):
        with open(neural_path) as f:
            neural_metrics = json.load(f)

    return config, products_df, pairs_df, embeddings, history, eval_results, neural_metrics


# ─── Load data ────────────────────────────────────────────────────────────────
config, products_df, pairs_df, embeddings, training_history, eval_results, neural_metrics = load_all_data()

# Create matcher
matcher = ProductMatcher(
    text_embeddings=embeddings["text"],
    image_embeddings=embeddings["image"],
    graph_embeddings=embeddings["graph"],
    text_weight=config["fusion"]["text_weight"],
    image_weight=config["fusion"]["image_weight"],
    graph_weight=config["fusion"]["graph_weight"],
    threshold=config["matching"]["threshold"],
)

# Create product ID to index mapping
pid_to_idx = {pid: idx for idx, pid in enumerate(products_df["product_id"])}


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔗 Navigation")
    page = st.radio(
        "Select Section",
        [
            "📊 Overview",
            "🔍 Product Matching",
            "🔎 Search Matches",
            "🌐 Federated Learning",
            "📈 Evaluation",
            "🕸️ Product Graph",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### ⚙️ Configuration")
    st.markdown(f"**Text weight:** {config['fusion']['text_weight']}")
    st.markdown(f"**Image weight:** {config['fusion']['image_weight']}")
    st.markdown(f"**Graph weight:** {config['fusion']['graph_weight']}")
    st.markdown(f"**Threshold:** {config['matching']['threshold']}")

    st.markdown("---")
    st.markdown(
        "<small>Federated Multimodal Product Matching<br>"
        "Research Prototype</small>",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.markdown('<h1 class="main-header">Federated Multimodal Product Matching</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Cross-Platform Product Entity Resolution using Text, Visual & Graph Representations</p>',
        unsafe_allow_html=True,
    )

    # ─── Key Metrics ─────────────────────────────────────────────────────
    n_products = len(products_df)
    n_platforms = products_df["platform"].nunique()
    n_pairs = len(pairs_df)
    n_matches = int(pairs_df["label"].sum())

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📦 Total Products", f"{n_products:,}")
    with col2:
        st.metric("🏪 Platforms", n_platforms)
    with col3:
        st.metric("🔗 Labeled Pairs", f"{n_pairs:,}")
    with col4:
        st.metric("✅ Matching Pairs", f"{n_matches:,}")

    st.markdown("---")

    # ─── Platform Distribution ────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Platform Distribution")
        platform_counts = products_df["platform"].value_counts()
        fig = px.pie(
            values=platform_counts.values,
            names=platform_counts.index,
            color_discrete_sequence=px.colors.sequential.Plasma_r,
            hole=0.4,
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#ccd6f6",
            height=350,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### Category Distribution")
        cat_counts = products_df["category"].value_counts().head(10)
        fig = px.bar(
            x=cat_counts.values,
            y=cat_counts.index,
            orientation="h",
            color=cat_counts.values,
            color_continuous_scale="Viridis",
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#ccd6f6",
            height=350,
            showlegend=False,
            xaxis_title="Count",
            yaxis_title="",
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ─── Architecture Diagram ─────────────────────────────────────────────
    st.markdown("### 🏗️ System Architecture")
    st.code("""
    ┌─────────────────────────────────────────────────────────────┐
    │                  E-Commerce Platforms                        │
    │         Platform A    Platform B    Platform C               │
    │             │              │             │                   │
    │             └──────────────┼─────────────┘                   │
    │                           │                                  │
    │                  Local Product Data                          │
    │             ┌─────────────┼─────────────┐                    │
    │             ▼             ▼             ▼                    │
    │        Text Encoder  Image Encoder  Graph Encoder           │
    │          (SBERT)       (CLIP)       (NetworkX)              │
    │             │             │             │                    │
    │             └─────────────┼─────────────┘                    │
    │                           ▼                                  │
    │                  Multimodal Fusion                           │
    │                           │                                  │
    │                  Product Embedding                           │
    │                           │                                  │
    │              ┌────────────┼────────────┐                     │
    │              ▼            ▼            ▼                     │
    │          Client A    Client B    Client C                    │
    │         (local train) (local train) (local train)           │
    │              │            │            │                     │
    │              └────────────┼────────────┘                     │
    │                           ▼                                  │
    │                    FedAvg Server                             │
    │                           │                                  │
    │                    Global Model                              │
    │                           │                                  │
    │              Match / No Match + Score                        │
    └─────────────────────────────────────────────────────────────┘
    """, language="text")

    # ─── Current Model Performance ────────────────────────────────────────
    if eval_results is not None:
        st.markdown("### 📊 Current Model Performance")
        best_result = eval_results[eval_results["modality"] == "text_image_graph"]
        if not best_result.empty:
            row = best_result.iloc[0]
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("Accuracy", f"{row['accuracy']:.4f}")
            with col2:
                st.metric("Precision", f"{row['precision']:.4f}")
            with col3:
                st.metric("Recall", f"{row['recall']:.4f}")
            with col4:
                st.metric("F1 Score", f"{row['f1']:.4f}")
            with col5:
                st.metric("ROC-AUC", f"{row['roc_auc']:.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2: PRODUCT MATCHING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Product Matching":
    st.markdown("## 🔍 Product Matching")
    st.markdown("Compare two products and see per-modality similarity scores.")

    col1, col2 = st.columns(2)

    # Product selection
    product_list = products_df["product_id"].tolist()
    product_labels = [
        f"{row['product_id']} | {row['platform']} | {str(row['title'])[:60]}"
        for _, row in products_df.iterrows()
    ]

    with col1:
        st.markdown("### Product A")
        idx_a = st.selectbox("Select Product A", range(len(product_labels)),
                              format_func=lambda x: product_labels[x], key="prod_a")

    with col2:
        st.markdown("### Product B")
        # Default to a different product
        default_b = min(idx_a + 1, len(product_labels) - 1)
        idx_b = st.selectbox("Select Product B", range(len(product_labels)),
                              format_func=lambda x: product_labels[x],
                              index=default_b, key="prod_b")

    if st.button("🔍 Compare Products", type="primary", use_container_width=True):
        # Show product details
        col1, col_mid, col2 = st.columns([5, 1, 5])

        prod_a = products_df.iloc[idx_a]
        prod_b = products_df.iloc[idx_b]

        with col1:
            st.markdown(f"**Title:** {prod_a['title']}")
            st.markdown(f"**Platform:** `{prod_a['platform']}`")
            st.markdown(f"**Brand:** {prod_a['brand']}")
            st.markdown(f"**Category:** {prod_a['category']}")
            desc_a = str(prod_a.get('description', ''))[:200]
            if desc_a and desc_a != 'nan':
                st.markdown(f"**Description:** {desc_a}...")

        with col_mid:
            st.markdown("<br><br><h2 style='text-align:center;'>VS</h2>", unsafe_allow_html=True)

        with col2:
            st.markdown(f"**Title:** {prod_b['title']}")
            st.markdown(f"**Platform:** `{prod_b['platform']}`")
            st.markdown(f"**Brand:** {prod_b['brand']}")
            st.markdown(f"**Category:** {prod_b['category']}")
            desc_b = str(prod_b.get('description', ''))[:200]
            if desc_b and desc_b != 'nan':
                st.markdown(f"**Description:** {desc_b}...")

        # Compute similarity
        st.markdown("---")
        sim = matcher.compute_similarity(idx_a, idx_b)

        # Display results
        st.markdown("### Similarity Scores")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            text_pct = sim["text_similarity"] * 100
            st.metric("📝 Text Similarity", f"{text_pct:.1f}%")
            st.progress(sim["text_similarity"])

        with col2:
            img_pct = sim["image_similarity"] * 100
            st.metric("🖼️ Image Similarity", f"{img_pct:.1f}%")
            st.progress(sim["image_similarity"])

        with col3:
            graph_pct = sim["graph_similarity"] * 100
            st.metric("🕸️ Graph Similarity", f"{graph_pct:.1f}%")
            st.progress(max(0, sim["graph_similarity"]))

        with col4:
            overall_pct = sim["overall_similarity"] * 100
            st.metric("🎯 Overall Similarity", f"{overall_pct:.1f}%")
            st.progress(max(0, min(1, sim["overall_similarity"])))

        # Match verdict
        st.markdown("---")
        if sim["match"]:
            st.success(f"✅ **MATCHED** — Confidence: {sim['confidence']:.1f}%")
        else:
            st.error(f"❌ **NO MATCH** — Confidence: {sim['confidence']:.1f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3: SEARCH MATCHES
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔎 Search Matches":
    st.markdown("## 🔎 Search Product Matches")
    st.markdown("Find top matching products from other platforms.")

    product_labels = [
        f"{row['product_id']} | {row['platform']} | {str(row['title'])[:60]}"
        for _, row in products_df.iterrows()
    ]

    query_idx = st.selectbox(
        "Select Query Product",
        range(len(product_labels)),
        format_func=lambda x: product_labels[x],
    )

    top_k = st.slider("Number of matches", 3, 20, 10)

    if st.button("🔎 Find Matches", type="primary", use_container_width=True):
        query_prod = products_df.iloc[query_idx]
        st.markdown(f"### Query: {query_prod['title']}")
        st.markdown(f"**Platform:** `{query_prod['platform']}` | **Brand:** {query_prod['brand']} | **Category:** {query_prod['category']}")

        st.markdown("---")

        # Get candidates from other platforms
        other_platforms = products_df[products_df["platform"] != query_prod["platform"]]
        candidate_indices = other_platforms.index.values

        # Find top matches
        matches = matcher.find_top_matches(query_idx, candidate_indices, top_k=top_k)

        if matches:
            for rank, match in enumerate(matches, 1):
                cand_idx = match["candidate_index"]
                cand = products_df.iloc[cand_idx]

                confidence = match["overall_similarity"] * 100
                color = "green" if match["match"] else "orange" if confidence > 50 else "red"

                with st.container():
                    col1, col2, col3 = st.columns([1, 6, 3])
                    with col1:
                        st.markdown(f"### #{rank}")
                    with col2:
                        st.markdown(f"**{cand['title']}**")
                        st.markdown(f"Platform: `{cand['platform']}` | Brand: {cand['brand']} | Category: {cand['category']}")
                    with col3:
                        st.metric("Confidence", f"{confidence:.1f}%")
                        if match["match"]:
                            st.success("MATCH ✓")
                        else:
                            st.warning("No Match")

                    # Expandable details
                    with st.expander("Details"):
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Text", f"{match['text_similarity']*100:.1f}%")
                        c2.metric("Image", f"{match['image_similarity']*100:.1f}%")
                        c3.metric("Graph", f"{match['graph_similarity']*100:.1f}%")

                    st.markdown("---")
        else:
            st.info("No matches found.")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4: FEDERATED LEARNING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🌐 Federated Learning":
    st.markdown("## 🌐 Federated Learning")

    if training_history is None:
        st.warning("⚠️ No training history found. Run `python scripts/train.py` first.")
        st.markdown("### Federated Architecture")
        st.code("""
        Client A (Amazon)    ─────┐
        Client B (Google_1)  ─────┼────> Federated Server
        Client C (Google_2)  ─────┘           │
                                              ▼
                                           FedAvg
                                              │
                                        Global Model
                                              │
                                    Redistributed to Clients
        """)
    else:
        # ─── Client Information ───────────────────────────────────────────
        st.markdown("### Federated Clients")

        platforms = products_df["platform"].unique()
        cols = st.columns(len(platforms))

        for i, platform in enumerate(platforms):
            n_prods = len(products_df[products_df["platform"] == platform])
            with cols[i]:
                platform_name = platform.replace("_", " ").title()
                st.markdown(f"#### 🏪 {platform_name}")
                st.metric("Products", f"{n_prods:,}")
                st.success("✅ Local Training Complete")

        st.markdown("---")

        # ─── Training Curves ──────────────────────────────────────────────
        st.markdown("### Training Progress")

        rounds_data = training_history.get("rounds", [])
        if rounds_data:
            round_nums = [r["round"] for r in rounds_data]
            avg_losses = [r["avg_loss"] for r in rounds_data]

            # Check if metrics are available
            has_metrics = "metrics" in rounds_data[0] and rounds_data[0]["metrics"]

            if has_metrics:
                f1_scores = [r["metrics"].get("f1", 0) for r in rounds_data]
                accuracies = [r["metrics"].get("accuracy", 0) for r in rounds_data]
                roc_aucs = [r["metrics"].get("roc_auc", 0) for r in rounds_data]

                col1, col2 = st.columns(2)

                with col1:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=round_nums, y=f1_scores,
                        mode="lines+markers",
                        name="F1 Score",
                        line=dict(color="#64ffda", width=3),
                        marker=dict(size=10),
                    ))
                    fig.add_trace(go.Scatter(
                        x=round_nums, y=accuracies,
                        mode="lines+markers",
                        name="Accuracy",
                        line=dict(color="#bd93f9", width=3),
                        marker=dict(size=10),
                    ))
                    fig.update_layout(
                        title="F1 Score & Accuracy per Round",
                        xaxis_title="Federated Round",
                        yaxis_title="Score",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#ccd6f6",
                        height=400,
                        yaxis=dict(range=[0, 1]),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=round_nums, y=avg_losses,
                        mode="lines+markers",
                        name="Avg Loss",
                        line=dict(color="#ff6464", width=3),
                        marker=dict(size=10),
                    ))
                    fig.update_layout(
                        title="Average Loss per Round",
                        xaxis_title="Federated Round",
                        yaxis_title="Loss",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#ccd6f6",
                        height=400,
                    )
                    st.plotly_chart(fig, use_container_width=True)

                # Metrics table
                st.markdown("### Per-Round Metrics")
                metrics_table = pd.DataFrame({
                    "Round": round_nums,
                    "Avg Loss": [f"{l:.4f}" for l in avg_losses],
                    "Accuracy": [f"{a:.4f}" for a in accuracies],
                    "F1 Score": [f"{f:.4f}" for f in f1_scores],
                    "ROC-AUC": [f"{a:.4f}" for a in roc_aucs],
                })
                st.dataframe(metrics_table, use_container_width=True, hide_index=True)
            else:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=round_nums, y=avg_losses,
                    mode="lines+markers",
                    name="Avg Loss",
                    line=dict(color="#ff6464", width=3),
                ))
                fig.update_layout(
                    title="Training Loss per Round",
                    xaxis_title="Federated Round",
                    yaxis_title="Loss",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#ccd6f6",
                )
                st.plotly_chart(fig, use_container_width=True)

        # ─── Privacy Note ─────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 🔒 Privacy Architecture")
        st.info(
            "**This prototype demonstrates:**\n"
            "- Raw product data stays with each client\n"
            "- Only model parameter updates are shared\n"
            "- FedAvg aggregation on the server\n\n"
            "**Future enhancements (not implemented):**\n"
            "- Secure aggregation\n"
            "- Differential privacy\n"
            "- Encrypted communication"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5: EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Evaluation":
    st.markdown("## 📈 Evaluation Results")

    if eval_results is None:
        st.warning("⚠️ No evaluation results found. Run `python scripts/evaluate.py` first.")
    else:
        # ─── Modality Comparison Table ────────────────────────────────────
        st.markdown("### Modality Comparison")

        display_df = eval_results.copy()
        display_df.columns = [c.replace("_", " ").title() for c in display_df.columns]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        # ─── Bar Chart Comparison ─────────────────────────────────────────
        st.markdown("### Performance by Modality")

        fig = go.Figure()
        modalities = eval_results["modality"].tolist()
        modality_labels = [m.replace("_", " ").title() for m in modalities]

        for metric, color in [
            ("accuracy", "#64ffda"),
            ("precision", "#bd93f9"),
            ("recall", "#ff79c6"),
            ("f1", "#f1fa8c"),
            ("roc_auc", "#8be9fd"),
        ]:
            if metric in eval_results.columns:
                fig.add_trace(go.Bar(
                    name=metric.replace("_", " ").upper(),
                    x=modality_labels,
                    y=eval_results[metric].tolist(),
                    marker_color=color,
                ))

        fig.update_layout(
            barmode="group",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#ccd6f6",
            height=500,
            yaxis=dict(range=[0, 1], title="Score"),
            xaxis_title="Modality",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

        # ─── Neural Model Results ─────────────────────────────────────────
        if neural_metrics:
            st.markdown("---")
            st.markdown("### 🧠 Neural Fusion Model (Federated)")

            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("Accuracy", f"{neural_metrics.get('accuracy', 0):.4f}")
            with col2:
                st.metric("Precision", f"{neural_metrics.get('precision', 0):.4f}")
            with col3:
                st.metric("Recall", f"{neural_metrics.get('recall', 0):.4f}")
            with col4:
                st.metric("F1 Score", f"{neural_metrics.get('f1', 0):.4f}")
            with col5:
                st.metric("ROC-AUC", f"{neural_metrics.get('roc_auc', 0):.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6: PRODUCT GRAPH
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🕸️ Product Graph":
    st.markdown("## 🕸️ Product Linkage Graph")
    st.markdown("Visualize the product relationship graph showing brand, category, and seller connections.")

    # Build graph
    @st.cache_resource
    def build_graph():
        graph = ProductGraph()
        graph.build_from_products(products_df)
        return graph

    graph = build_graph()

    # Select product to center on
    product_labels = [
        f"{row['product_id']} | {str(row['title'])[:50]}"
        for _, row in products_df.iterrows()
    ]

    col1, col2 = st.columns([3, 1])
    with col1:
        center_idx = st.selectbox(
            "Center product",
            range(len(product_labels)),
            format_func=lambda x: product_labels[x],
        )
    with col2:
        depth = st.slider("Graph depth", 1, 3, 2)
        max_nodes = st.slider("Max nodes", 10, 100, 40)

    center_pid = products_df.iloc[center_idx]["product_id"]
    subgraph = graph.get_subgraph_for_visualization(center_pid, depth=depth, max_nodes=max_nodes)

    if subgraph.number_of_nodes() == 0:
        st.warning("No graph data available for this product.")
    else:
        # Create Plotly graph
        pos = nx.spring_layout(subgraph, seed=42, k=2)

        # Color map by node type
        color_map = {
            "product": "#64ffda",
            "brand": "#bd93f9",
            "category": "#ff79c6",
            "seller": "#f1fa8c",
            "price_bucket": "#8be9fd",
        }

        # Edges
        edge_x, edge_y = [], []
        for u, v in subgraph.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            mode="lines",
            line=dict(width=1, color="rgba(150,150,150,0.3)"),
            hoverinfo="none",
        )

        # Nodes
        node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
        for node in subgraph.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            node_type = subgraph.nodes[node].get("node_type", "unknown")
            node_color.append(color_map.get(node_type, "#cccccc"))
            node_size.append(15 if node_type == "product" else 10)

            # Label
            if node_type == "product":
                idx = pid_to_idx.get(node)
                if idx is not None and idx < len(products_df):
                    title = str(products_df.iloc[idx]["title"])[:40]
                    node_text.append(f"{node}<br>{title}")
                else:
                    node_text.append(node)
            else:
                node_text.append(node)

        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode="markers+text",
            hovertext=node_text,
            hoverinfo="text",
            marker=dict(
                size=node_size,
                color=node_color,
                line=dict(width=1, color="rgba(255,255,255,0.3)"),
            ),
        )

        fig = go.Figure(data=[edge_trace, node_trace])
        fig.update_layout(
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#ccd6f6",
            height=600,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            margin=dict(l=0, r=0, t=0, b=0),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Legend
        st.markdown("**Legend:**")
        legend_cols = st.columns(5)
        for i, (node_type, color) in enumerate(color_map.items()):
            with legend_cols[i]:
                st.markdown(f"🟢 **{node_type.replace('_', ' ').title()}**")

        # Stats
        st.markdown(f"**Subgraph:** {subgraph.number_of_nodes()} nodes, {subgraph.number_of_edges()} edges")
