
import streamlit as st
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="TruthTrace AI",
    page_icon="🔎",
    layout="wide"
)

DATA_DIR = Path("data")
RAW_FILE = DATA_DIR / "raw" / "social_posts.csv"
PAIRS_FILE = DATA_DIR / "processed" / "similar_posts.csv"
SCORES_FILE = DATA_DIR / "processed" / "coordination_scores.csv"

st.title("🔎 TruthTrace AI")
st.caption("Social Media Coordination Investigation Platform")

if not all(p.exists() for p in [RAW_FILE, PAIRS_FILE, SCORES_FILE]):
    st.error("Dataset or analysis files are missing. Run the analysis scripts first.")
    st.stop()

posts = pd.read_csv(RAW_FILE)
pairs = pd.read_csv(PAIRS_FILE)
scores = pd.read_csv(SCORES_FILE)

# Summary metrics
c1, c2, c3, c4 = st.columns(4)

c1.metric("Posts analysed", f"{len(posts):,}")
c2.metric("Unique agents", posts["agent_id"].nunique())
c3.metric("Similar post pairs", len(pairs))
c4.metric("Candidate relationships", len(scores))

st.divider()

tab1, tab2, tab3 = st.tabs([
    "Overview",
    "Similar Posts",
    "Account Network"
])

with tab1:
    st.subheader("Dataset overview")

    left, right = st.columns(2)

    with left:
        st.write("Posts per simulation round")
        round_counts = posts.groupby("round").size()
        st.bar_chart(round_counts)

    with right:
        st.write("Top accounts by post count")
        agent_counts = posts["agent_id"].value_counts().head(10)
        st.bar_chart(agent_counts)

    st.subheader("Recent dataset records")
    st.dataframe(posts.head(20), use_container_width=True)

with tab2:
    st.subheader("Similar-post evidence")

    if pairs.empty:
        st.info("No similar cross-account pairs were detected.")
    else:
        min_similarity = st.slider(
            "Minimum text similarity",
            min_value=0.0,
            max_value=1.0,
            value=0.65,
            step=0.05
        )

        filtered = pairs[
            pairs["similarity"] >= min_similarity
        ].copy()

        st.write(f"Matching pairs: {len(filtered)}")
        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

with tab3:
    st.subheader("Account relationship network")

    if scores.empty:
        st.info("No candidate relationships available.")
    else:
        graph = nx.Graph()

        for _, row in scores.iterrows():
            graph.add_edge(
                str(row["agent_1"]),
                str(row["agent_2"]),
                score=float(row["coordination_score"])
            )

        # Deterministic layout for reproducible screenshots
        pos = nx.spring_layout(graph, seed=42)

        edge_x, edge_y = [], []

        for u, v in graph.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]

            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        edge_trace = go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            hoverinfo="none",
            line=dict(width=1.5, color="#8B9BB4")
        )

        node_x, node_y, labels, hover = [], [], [], []

        for node in graph.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            labels.append(node)
            hover.append(
                f"Account: {node}<br>"
                f"Connections: {graph.degree(node)}"
            )

        node_trace = go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=labels,
            textposition="top center",
            hovertext=hover,
            hoverinfo="text",
            marker=dict(size=24, line=dict(width=1))
        )

        fig = go.Figure(data=[edge_trace, node_trace])

        fig.update_layout(
            showlegend=False,
            height=550,
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(visible=False),
            yaxis=dict(visible=False)
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Ranked candidate relationships")
        st.dataframe(
            scores.sort_values(
                "coordination_score", ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Scores are heuristic investigation indicators, "
            "not probabilities or proof of coordination."
        )

st.divider()
st.caption(
    "TruthTrace AI | Synthetic research data | "
    "Findings require verification."
)
