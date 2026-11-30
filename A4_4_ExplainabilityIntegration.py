import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# A4.4 — EXPLAINABILITY INTEGRATION
# ============================================================
# Generates grounded explanations for the final recommendations
# using the actual Content, CF, Hybrid, Personality and Final
# scores produced by A4.3.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

INPUT_FILE = MODELS_DIR / "a4_3_final_ranking_demo.csv"
OUTPUT_FILE = MODELS_DIR / "a4_4_explainable_recommendations.csv"
SUMMARY_FILE = MODELS_DIR / "a4_4_explainability_summary.txt"


# ------------------------------------------------------------
# 1. Load A4.3 results
# ------------------------------------------------------------

print("=" * 70)
print("A4.4 — EXPLAINABILITY INTEGRATION")
print("=" * 70)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Required file not found:\n{INPUT_FILE}\n"
        "Run A4_3_FinalRankingIntegration.py first."
    )

df = pd.read_csv(INPUT_FILE)

print(f"\nLoaded recommendations: {len(df)}")


# ------------------------------------------------------------
# 2. Identify score columns
# ------------------------------------------------------------

required_columns = [
    "title",
    "content_score",
    "cf_score",
    "hybrid_score",
    "personality_score",
    "final_score"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}\n"
        f"Available columns: {list(df.columns)}"
    )


# ------------------------------------------------------------
# 3. Generate signal-level explanations
# ------------------------------------------------------------

def generate_explanation(row):

    content = float(row["content_score"])
    cf = float(row["cf_score"])
    hybrid = float(row["hybrid_score"])
    personality = float(row["personality_score"])
    final = float(row["final_score"])

    reasons = []

    # Content explanation
    if content >= 0.75:
        reasons.append(
            "strong content similarity to the user's movie preferences"
        )
    elif content >= 0.55:
        reasons.append(
            "moderate content similarity to the user's movie preferences"
        )

    # Collaborative explanation
    if cf >= 0.85:
        reasons.append(
            "a high collaborative-filtering preference score"
        )
    elif cf >= 0.70:
        reasons.append(
            "a positive collaborative-filtering preference score"
        )

    # Personality explanation
    if personality >= 0.90:
        reasons.append(
            "a very high personality-based preference score"
        )
    elif personality >= 0.75:
        reasons.append(
            "a strong personality-based preference score"
        )
    elif personality >= 0.60:
        reasons.append(
            "a moderate personality-based preference score"
        )

    # Fallback
    if not reasons:
        reasons.append(
            "combined evidence from the recommendation model"
        )

    # Construct explanation
    if len(reasons) == 1:
        reason_text = reasons[0]
    elif len(reasons) == 2:
        reason_text = reasons[0] + " and " + reasons[1]
    else:
        reason_text = ", ".join(reasons[:-1]) + ", and " + reasons[-1]

    explanation = (
        f"Recommended because it has {reason_text}. "
        f"The resulting final recommendation score is {final:.3f}."
    )

    return explanation


df["explanation"] = df.apply(generate_explanation, axis=1)


# ------------------------------------------------------------
# 4. Add explicit score contribution information
# ------------------------------------------------------------

# Validated A4.2 weights
HYBRID_WEIGHT = 0.4
PERSONALITY_WEIGHT = 0.6

df["hybrid_contribution"] = (
    HYBRID_WEIGHT * df["hybrid_score"]
)

df["personality_contribution"] = (
    PERSONALITY_WEIGHT * df["personality_score"]
)


# ------------------------------------------------------------
# 5. Add dominant recommendation signal
# ------------------------------------------------------------

def dominant_signal(row):

    signals = {
        "Content Similarity": row["content_score"],
        "Collaborative Filtering": row["cf_score"],
        "Personality Preference": row["personality_score"]
    }

    return max(signals, key=signals.get)


df["dominant_signal"] = df.apply(dominant_signal, axis=1)


# ------------------------------------------------------------
# 6. Rank recommendations
# ------------------------------------------------------------

df = df.sort_values(
    by="final_score",
    ascending=False
).reset_index(drop=True)

df["rank"] = np.arange(1, len(df) + 1)


# ------------------------------------------------------------
# 7. Reorder columns
# ------------------------------------------------------------

preferred_columns = [
    "rank",
    "movie_id",
    "title",
    "content_score",
    "cf_score",
    "hybrid_score",
    "personality_score",
    "hybrid_contribution",
    "personality_contribution",
    "final_score",
    "dominant_signal",
    "explanation"
]

available_columns = [
    col for col in preferred_columns
    if col in df.columns
]

df = df[available_columns]


# ------------------------------------------------------------
# 8. Save explainable recommendations
# ------------------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(f"\nSaved explainable recommendations:")
print(OUTPUT_FILE)


# ------------------------------------------------------------
# 9. Create research summary
# ------------------------------------------------------------

summary = f"""
A4.4 — Explainability Integration
=================================

Purpose
-------
This stage integrates explanation generation with the final
personality-aware recommendation ranking.

Input
-----
A4.3 final ranking output:
{INPUT_FILE.name}

Validated ranking weights
------------------------
Hybrid contribution weight       : {HYBRID_WEIGHT}
Personality contribution weight  : {PERSONALITY_WEIGHT}

Explanation signals
-------------------
1. Content similarity
2. Collaborative-filtering preference
3. Personality-based preference
4. Final recommendation score

Explanation design
------------------
Each recommendation receives an explanation generated directly
from the model's calculated scores.

The system does not invent user preferences or movie attributes.
Explanations are grounded in the numerical signals generated
during recommendation.

Output
------
{OUTPUT_FILE.name}

Research interpretation
-----------------------
The explainability layer improves transparency by showing which
recommendation signals contributed to the final ranking.

The current prototype demonstrates post-hoc, score-grounded
explanations. It does not claim causal explanations or inherently
interpretable model behavior.

Important integration limitation
--------------------------------
The A4.3 demonstration combines MovieLens user 1 with an independent
Personality-2018 profile because the two datasets use different user
identifiers and do not establish that both records belong to the
same real person.

Therefore, this output is an integration/prototype demonstration
rather than a real-person personality-grounded evaluation.
"""

with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
    f.write(summary.strip())

print(f"Saved summary:")
print(SUMMARY_FILE)


# ------------------------------------------------------------
# 10. Display top recommendations
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("TOP EXPLAINABLE RECOMMENDATIONS")
print("=" * 70)

for _, row in df.head(10).iterrows():

    print(f"\n#{int(row['rank'])} — {row['title']}")
    print(
        f"Content       : {row['content_score']:.4f}"
    )
    print(
        f"Collaborative : {row['cf_score']:.4f}"
    )
    print(
        f"Hybrid        : {row['hybrid_score']:.4f}"
    )
    print(
        f"Personality   : {row['personality_score']:.4f}"
    )
    print(
        f"Final         : {row['final_score']:.4f}"
    )
    print(
        f"Dominant      : {row['dominant_signal']}"
    )
    print(
        f"Explanation   : {row['explanation']}"
    )

print("\n" + "=" * 70)
print("A4.4 COMPLETED SUCCESSFULLY")
print("=" * 70)