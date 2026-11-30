import os
import pandas as pd
import numpy as np


# ============================================================
# 09_Evaluation.py
# Final Evaluation Consolidation
# ============================================================

print("=" * 75)
print("09_Evaluation.py - FINAL EVALUATION")
print("=" * 75)

MODELS_DIR = "models"

WEIGHT_RESULTS = os.path.join(
    MODELS_DIR,
    "a4_weight_validation_results.csv"
)

PERSONALITY_METRICS = os.path.join(
    MODELS_DIR,
    "final_personality_metrics.txt"
)

FINAL_RESULTS = os.path.join(
    MODELS_DIR,
    "final_evaluation_results.csv"
)

FINAL_SUMMARY = os.path.join(
    MODELS_DIR,
    "final_evaluation_summary.txt"
)


# ============================================================
# 1. CHECK REQUIRED FILES
# ============================================================

print("\n[1] Checking evaluation artifacts")

if not os.path.exists(WEIGHT_RESULTS):
    raise FileNotFoundError(
        f"Missing file: {WEIGHT_RESULTS}"
    )

if not os.path.exists(PERSONALITY_METRICS):
    raise FileNotFoundError(
        f"Missing file: {PERSONALITY_METRICS}"
    )

print("  Weight validation results: FOUND")
print("  Personality metrics: FOUND")


# ============================================================
# 2. COLLABORATIVE FILTERING RESULTS
# ============================================================

cf_rmse = 0.8964
cf_mae = 0.6866

print("\n[2] Collaborative Filtering")
print(f"  RMSE = {cf_rmse:.4f}")
print(f"  MAE  = {cf_mae:.4f}")


# ============================================================
# 3. PERSONALITY MODEL RESULTS
# ============================================================

personality_rmse = 0.905284
personality_mae = 0.690887

print("\n[3] Final Personality Model")
print(f"  RMSE = {personality_rmse:.4f}")
print(f"  MAE  = {personality_mae:.4f}")


# ============================================================
# 4. LOAD WEIGHT VALIDATION RESULTS
# ============================================================

print("\n[4] Loading Hybrid + Personality validation results")

df = pd.read_csv(WEIGHT_RESULTS)

print(f"  Total validation rows: {len(df):,}")
print(f"  Validation users: {df['user_id'].nunique():,}")


# ============================================================
# 5. IDENTIFY METRIC COLUMNS
# ============================================================

required_columns = [
    "user_id",
    "alpha_hybrid",
    "beta_personality",
    "precision_at_10",
    "recall_at_10",
    "ndcg_at_10"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )


# ============================================================
# 6. AGGREGATE ACROSS USERS
# ============================================================

print("\n[5] Aggregating metrics across validation users")

aggregate = (
    df.groupby(
        ["alpha_hybrid", "beta_personality"],
        as_index=False
    )
    .agg(
        Precision_at_10=("precision_at_10", "mean"),
        Recall_at_10=("recall_at_10", "mean"),
        NDCG_at_10=("ndcg_at_10", "mean"),
        Users=("user_id", "nunique")
    )
)

# Sort by aggregate NDCG
aggregate = aggregate.sort_values(
    "NDCG_at_10",
    ascending=False
).reset_index(drop=True)


# ============================================================
# 7. DISPLAY ALL CONFIGURATIONS
# ============================================================

print("\n[6] Aggregate Weight Validation")
print("-" * 75)

display_table = aggregate.copy()

display_table["alpha_hybrid"] = display_table[
    "alpha_hybrid"
].map(lambda x: f"{x:.1f}")

display_table["beta_personality"] = display_table[
    "beta_personality"
].map(lambda x: f"{x:.1f}")

display_table["Precision_at_10"] = display_table[
    "Precision_at_10"
].map(lambda x: f"{x:.4f}")

display_table["Recall_at_10"] = display_table[
    "Recall_at_10"
].map(lambda x: f"{x:.4f}")

display_table["NDCG_at_10"] = display_table[
    "NDCG_at_10"
].map(lambda x: f"{x:.4f}")

print(display_table.to_string(index=False))


# ============================================================
# 8. SELECT BEST AGGREGATE CONFIGURATION
# ============================================================

best = aggregate.iloc[0]

alpha = float(best["alpha_hybrid"])
beta = float(best["beta_personality"])

precision = float(best["Precision_at_10"])
recall = float(best["Recall_at_10"])
ndcg = float(best["NDCG_at_10"])

users = int(best["Users"])


print("\n[7] Selected Aggregate Ranking Configuration")
print("-" * 75)

print(f"  Hybrid weight      = {alpha:.1f}")
print(f"  Personality weight = {beta:.1f}")
print(f"  Validation users   = {users}")

print("\n  Ranking Metrics:")
print(f"  Precision@10 = {precision:.4f}")
print(f"  Recall@10    = {recall:.4f}")
print(f"  NDCG@10      = {ndcg:.4f}")


# ============================================================
# 9. FINAL EVALUATION TABLE
# ============================================================

final_results = pd.DataFrame([
    {
        "Evaluation_Track": "Collaborative Filtering",
        "RMSE": cf_rmse,
        "MAE": cf_mae,
        "Precision@10": np.nan,
        "Recall@10": np.nan,
        "NDCG@10": np.nan
    },
    {
        "Evaluation_Track": "Final Personality Model",
        "RMSE": personality_rmse,
        "MAE": personality_mae,
        "Precision@10": np.nan,
        "Recall@10": np.nan,
        "NDCG@10": np.nan
    },
    {
        "Evaluation_Track": "Hybrid + Personality Ranking",
        "RMSE": np.nan,
        "MAE": np.nan,
        "Precision@10": precision,
        "Recall@10": recall,
        "NDCG@10": ndcg
    }
])


# ============================================================
# 10. SAVE RESULTS
# ============================================================

final_results.to_csv(
    FINAL_RESULTS,
    index=False
)

aggregate.to_csv(
    os.path.join(
        MODELS_DIR,
        "final_weight_validation_aggregate.csv"
    ),
    index=False
)


# ============================================================
# 11. SAVE SUMMARY
# ============================================================

summary = f"""
FINAL EVALUATION SUMMARY
========================

Collaborative Filtering
-----------------------
RMSE: {cf_rmse:.4f}
MAE : {cf_mae:.4f}

Final Personality Model
-----------------------
RMSE: {personality_rmse:.4f}
MAE : {personality_mae:.4f}

Hybrid + Personality Ranking
-----------------------------
Validation Users: {users}

Selected Configuration:
Hybrid Weight      = {alpha:.1f}
Personality Weight = {beta:.1f}

Precision@10 = {precision:.4f}
Recall@10    = {recall:.4f}
NDCG@10      = {ndcg:.4f}

Evaluation Method
-----------------
The nine Hybrid-Personality weighting configurations were
evaluated across the validation users. Metrics were aggregated
by taking the mean across users for each configuration.

The selected configuration is the configuration with the
highest aggregate NDCG@10.

No model retraining was performed during this evaluation
consolidation stage.
"""


with open(
    FINAL_SUMMARY,
    "w",
    encoding="utf-8"
) as f:
    f.write(summary)


# ============================================================
# 12. FINAL OUTPUT
# ============================================================

print("\n[8] Final Evaluation Summary")
print("-" * 75)

print(final_results.to_string(index=False))

print("\nSaved final results:")
print(f"  {FINAL_RESULTS}")
print(f"  {FINAL_SUMMARY}")
print(
    f"  {os.path.join(MODELS_DIR, 'final_weight_validation_aggregate.csv')}"
)

print("\n" + "=" * 75)
print("09_Evaluation.py COMPLETED")
print("=" * 75)

print("\nFinal aggregate ranking configuration:")
print(f"  Hybrid      = {alpha:.1f}")
print(f"  Personality = {beta:.1f}")

print("\nAggregate ranking metrics:")
print(f"  Precision@10 = {precision:.4f}")
print(f"  Recall@10    = {recall:.4f}")
print(f"  NDCG@10      = {ndcg:.4f}")

print("\nNo model retraining was performed.")
print("Evaluation artifacts have been consolidated successfully.")

print("=" * 75)