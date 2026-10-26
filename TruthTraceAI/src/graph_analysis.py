
import pandas as pd
import networkx as nx
from pathlib import Path

INPUT_PATH = Path("data/processed/coordination_scores.csv")
OUTPUT_PATH = Path("data/processed/account_network.graphml")


def build_account_graph(scores):
    graph = nx.Graph()

    if scores.empty:
        return graph

    for _, row in scores.iterrows():
        agent_1 = str(row["agent_1"])
        agent_2 = str(row["agent_2"])

        graph.add_edge(
            agent_1,
            agent_2,
            weight=float(row["coordination_score"]),
            similarity=float(row["mean_similarity"]),
            matching_posts=int(row["matching_posts"]),
            same_round_matches=int(row["same_round_matches"]),
        )

    return graph


if __name__ == "__main__":
    scores = pd.read_csv(INPUT_PATH)

    graph = build_account_graph(scores)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, OUTPUT_PATH)

    print("Nodes (accounts):", graph.number_of_nodes())
    print("Edges (relationships):", graph.number_of_edges())
    print("Connected components:", nx.number_connected_components(graph))

    print("\nAccounts ranked by degree:")
    for account, degree in sorted(
        graph.degree(), key=lambda item: item[1], reverse=True
    ):
        print(f"{account}: {degree} connections")

    print("\nSaved graph to:", OUTPUT_PATH)
