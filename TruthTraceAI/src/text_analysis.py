
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path("data/raw/social_posts.csv")
OUTPUT_PATH = Path("data/processed/similar_posts.csv")


def find_similar_posts(df, threshold=0.65):
    required = {"agent_id", "round", "text"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    data = df.dropna(subset=["agent_id", "round", "text"]).copy()
    data["text"] = data["text"].astype(str).str.strip()
    data = data[data["text"] != ""].reset_index(drop=True)

    if len(data) < 2:
        return pd.DataFrame()

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1
    )

    try:
        matrix = vectorizer.fit_transform(data["text"])
    except ValueError:
        return pd.DataFrame()

    # Sparse matrix: only nonzero similarity pairs are returned
    similarity = cosine_similarity(
        matrix, dense_output=False
    ).tocoo()

    results = []

    for i, j, score in zip(
        similarity.row, similarity.col, similarity.data
    ):
        # Keep each pair once and exclude self-comparisons
        if i >= j or score < threshold:
            continue

        first = data.iloc[i]
        second = data.iloc[j]

        # Focus on coordination between different agents
        if first["agent_id"] == second["agent_id"]:
            continue

        same_round = first["round"] == second["round"]

        results.append({
            "agent_1": first["agent_id"],
            "agent_2": second["agent_id"],
            "round_1": first["round"],
            "round_2": second["round"],
            "same_round": same_round,
            "similarity": round(float(score), 3),
            "text_1": first["text"],
            "text_2": second["text"]
        })

    return pd.DataFrame(results)


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)

    # Start with 500 posts; increase after checking performance
    results = find_similar_posts(df.head(500), threshold=0.65)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)


    print("Posts analysed:", min(500, len(df)))
    print("Similar cross-account pairs:", len(results))

    if not results.empty:
        print("Same-round pairs:", int(results["same_round"].sum()))

        columns = [
            "agent_1",
            "agent_2",
            "round_1",
            "round_2",
            "same_round",
            "similarity",
        ]

        print("\nTop candidate pairs:")
        print(
            results.sort_values(
                ["same_round", "similarity"],
                ascending=[False, False]
            )[columns].head(10).to_string(index=False)
        )

        print("\nExample matched text:")
        for _, row in results.head(3).iterrows():
            print(f"\nAgents: {row['agent_1']} and {row['agent_2']}")
            print(f"Similarity: {row['similarity']}")
            print(f"Text A: {row['text_1'][:250]}")
            print(f"Text B: {row['text_2'][:250]}")
    else:
        print("No cross-account matches found at this threshold.")

    print("\nResults saved to:", OUTPUT_PATH)
