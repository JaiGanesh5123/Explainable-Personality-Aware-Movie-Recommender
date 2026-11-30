import os
import pandas as pd
import numpy as np


# ============================================================
# 08_Explainability.py
# Final Explainability Layer
# ============================================================

print("=" * 75)
print("08_Explainability.py - EXPLAINABILITY LAYER")
print("=" * 75)


MODELS_DIR = "models"

INPUT_FILE = os.path.join(
    MODELS_DIR,
    "a4_3_final_ranking_demo.csv"
)

OUTPUT_FILE = os.path.join(
    MODELS_DIR,
    "final_explainable_recommendations.csv"
)

SUMMARY_FILE = os.path.join(
    MODELS_DIR,
    "final_explainability_summary.txt"
)


# ============================================================
# 1. LOAD FINAL RANKING RESULTS
# ============================================================

print("\n[1] Loading final recommendation rankings")

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Required file not found: {INPUT_FILE}\n"
        "Run A4_3_FinalRankingIntegration.py first."
    )

df = pd.read_csv(INPUT_FILE)

print(f"  Recommendations loaded: {len(df)}")


# ============================================================
# 2. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "title",
    "content_score",
    "cf_score",
    "hybrid_score",
    "personality_score",
    "final_score"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

print("  Required score columns: FOUND")


# ============================================================
# 3. IDENTIFY DOMINANT RECOMMENDATION FACTOR
# ============================================================

print("\n[2] Determining dominant recommendation factors")


def determine_factor(row):

    content = float(row["content_score"])
    collaborative = float(row["cf_score"])
    personality = float(row["personality_score"])

    scores = {
        "Content Similarity": content,
        "Collaborative Preference": collaborative,
        "Personality Preference": personality
    }

    return max(
        scores,
        key=scores.get
    )


df["dominant_factor"] = df.apply(
    determine_factor,
    axis=1
)


# ============================================================
# 4. GENERATE EXPLANATIONS
# ============================================================

print("\n[3] Generating recommendation explanations")


def generate_explanation(row):

    content = float(row["content_score"])
    collaborative = float(row["cf_score"])
    personality = float(row["personality_score"])
    final_score = float(row["final_score"])

    explanation_parts = []

    # Content explanation
    if content >= 0.70:
        explanation_parts.append(
            "strong content similarity to the user's movie preferences"
        )
    elif content >= 0.50:
        explanation_parts.append(
            "moderate content similarity to the user's movie preferences"
        )

    # Collaborative explanation
    if collaborative >= 0.80:
        explanation_parts.append(
            "a high collaborative-filtering preference score"
        )
    elif collaborative >= 0.60:
        explanation_parts.append(
            "a moderate collaborative-filtering preference score"
        )

    # Personality explanation
    if personality >= 0.90:
        explanation_parts.append(
            "a very high personality-based preference score"
        )
    elif personality >= 0.75:
        explanation_parts.append(
            "a high personality-based preference score"
        )
    elif personality >= 0.60:
        explanation_parts.append(
            "a moderate personality-based preference score"
        )

    if len(explanation_parts) == 0:
        explanation_parts.append(
            "the combined recommendation model score"
        )

    if len(explanation_parts) == 1:

        explanation = (
            "Recommended because it has "
            + explanation_parts[0]
            + ". "
        )

    elif len(explanation_parts) == 2:

        explanation = (
            "Recommended because it has "
            + explanation_parts[0]
            + " and "
            + explanation_parts[1]
            + ". "
        )

    else:

        explanation = (
            "Recommended because it has "
            + ", ".join(explanation_parts[:-1])
            + ", and "
            + explanation_parts[-1]
            + ". "
        )

    explanation += (
        f"The resulting final recommendation score is "
        f"{final_score:.3f}."
    )

    return explanation


df["explanation"] = df.apply(
    generate_explanation,
    axis=1
)


# ============================================================
# 5. CREATE EXPLAINABILITY CATEGORY
# ============================================================

print("\n[4] Creating explainability categories")


def explainability_category(row):

    factor = row["dominant_factor"]

    if factor == "Content Similarity":
        return "Content-Based Explanation"

    if factor == "Collaborative Preference":
        return "Collaborative Explanation"

    return "Personality-Based Explanation"


df["explanation_type"] = df.apply(
    explainability_category,
    axis=1
)


# ============================================================
# 6. SORT BY FINAL RECOMMENDATION SCORE
# ============================================================

df = df.sort_values(
    "final_score",
    ascending=False
).reset_index(drop=True)

df["recommendation_rank"] = (
    np.arange(len(df)) + 1
)


# ============================================================
# 7. SAVE FINAL EXPLAINABLE RESULTS
# ============================================================

output_columns = [
    "recommendation_rank",
    "title",
    "content_score",
    "cf_score",
    "hybrid_score",
    "personality_score",
    "final_score",
    "dominant_factor",
    "explanation_type",
    "explanation"
]

output_df = df[output_columns].copy()

output_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 8. CREATE SUMMARY
# ============================================================

factor_counts = (
    df["dominant_factor"]
    .value_counts()
    .to_dict()
)

summary = f"""
FINAL EXPLAINABILITY SUMMARY
============================

Total recommendations analysed:
{len(df)}

Explainability factors
----------------------

Content Similarity:
{factor_counts.get("Content Similarity", 0)}

Collaborative Preference:
{factor_counts.get("Collaborative Preference", 0)}

Personality Preference:
{factor_counts.get("Personality Preference", 0)}

Recommendation scoring architecture
------------------------------------

Hybrid Score =
0.5 × Content Score
+
0.5 × Collaborative Filtering Score

Final Score =
0.4 × Hybrid Score
+
0.6 × Personality Score

The explainability layer converts these recommendation
components into human-readable explanations describing
the main factors contributing to each recommendation.

No model retraining was performed.
"""


with open(
    SUMMARY_FILE,
    "w",
    encoding="utf-8"
) as f:
    f.write(summary)


# ============================================================
# 9. DISPLAY TOP RECOMMENDATIONS
# ============================================================

print("\n[5] Top Explainable Recommendations")
print("-" * 75)

for _, row in output_df.head(10).iterrows():

    print(
        f"\n#{int(row['recommendation_rank'])} "
        f"{row['title']}"
    )

    print(
        f"  Content       : "
        f"{row['content_score']:.4f}"
    )

    print(
        f"  Collaborative : "
        f"{row['cf_score']:.4f}"
    )

    print(
        f"  Hybrid        : "
        f"{row['hybrid_score']:.4f}"
    )

    print(
        f"  Personality   : "
        f"{row['personality_score']:.4f}"
    )

    print(
        f"  Final Score   : "
        f"{row['final_score']:.4f}"
    )

    print(
        f"  Reason        : "
        f"{row['dominant_factor']}"
    )

    print(
        f"  Explanation   : "
        f"{row['explanation']}"
    )


# ============================================================
# 10. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("EXPLAINABILITY OUTPUTS SAVED")
print("=" * 75)

print(f"\n  {OUTPUT_FILE}")
print(f"  {SUMMARY_FILE}")

print("\nNo model retraining was performed.")

print("\n" + "=" * 75)
print("08_Explainability.py COMPLETED")
print("=" * 75)