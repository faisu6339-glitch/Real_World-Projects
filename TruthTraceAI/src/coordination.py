
import pandas as pd
from pathlib import Path

INPUT_PATH = Path("data/processed/similar_posts.csv")
OUTPUT_PATH = Path("data/processed/coordination_scores.csv")


def calculate_coordination_scores(pairs):
    if pairs.empty:
        return pd.DataFrame()

    required = {
        "agent_1",
        "agent_2",
        "similarity",
        "same_round"
    }

    missing = required - set(pairs.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = pairs.copy()

    df["similarity"] = pd.to_numeric(
        df["similarity"], errors="coerce"
    )
    df["same_round"] = (
        df["same_round"].astype(str).str.lower() == "true"
    )

    df = df.dropna(subset=["similarity"])
    df = df[df["agent_1"] != df["agent_2"]]

    if df.empty:
        return pd.DataFrame()

    # Aggregate repeated matches between each pair.
    results = (
        df.groupby(["agent_1", "agent_2"], as_index=False)
        .agg(
            matching_posts=("similarity", "size"),
            mean_similarity=("similarity", "mean"),
            max_similarity=("similarity", "max"),
            same_round_matches=("same_round", "sum"),
        )
    )

    # Transparent heuristic score, not a trained probability.
    results["coordination_score"] = (
        60 * results["mean_similarity"].clip(0, 1)
        + 25 * (
            results["same_round_matches"]
            / results["matching_posts"]
        )
        + 15 * (
            results["matching_posts"] / 3
        ).clip(upper=1)
    ).round(1)

    results["coordination_score"] = (
        results["coordination_score"].clip(0, 100)
    )

    return results.sort_values(
        "coordination_score", ascending=False
    )


if __name__ == "__main__":
    pairs = pd.read_csv(INPUT_PATH)

    scores = calculate_coordination_scores(pairs)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUTPUT_PATH, index=False)

    if scores.empty:
        print("No candidate account relationships to analyse.")
    else:
        print("Account relationships:", len(scores))
        print(scores.to_string(index=False))

    print("\nSaved to:", OUTPUT_PATH)
