import os
import pickle
import numpy as np
import pandas as pd
import requests
import streamlit as st

# ============================================================
# CONFIG
# ============================================================
st.set_page_config(
    page_title="Personality-Aware Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MOVIE_FILE = os.path.join(BASE_DIR, "dataset", "clean_movies.csv")
RANKING_FILE = os.path.join(BASE_DIR, "models", "a4_3_final_ranking_demo.csv")
PERSONALITY_MODEL_FILE = os.path.join(
    BASE_DIR, "models", "final_personality_genome_model.pkl"
)
# Public GitHub Release asset used by Streamlit Community Cloud when the
# large model file is not present in the repository checkout.
PERSONALITY_MODEL_URL = os.environ.get(
    "PERSONALITY_MODEL_URL",
    "https://github.com/JaiGanesh5123/Explainable-Personality-Aware-Movie-Recommender/releases/download/v1.0.0/final_personality_genome_model.pkl",
)
PCA_FEATURE_FILE = os.path.join(
    BASE_DIR, "models", "movie_genome_pca_features.csv"
)
LINKS_FILE = os.path.join(BASE_DIR, "dataset", "links.csv")

# ============================================================
# STYLING
st.markdown(r"""<style>
:root{--bg:#08090d;--panel:#11131a;--line:rgba(255,255,255,.09);--text:#f5f7fb;--muted:#9da3b4;--accent:#b99cff}
.stApp{background:radial-gradient(circle at 85% 5%,rgba(124,92,255,.14),transparent 28%),radial-gradient(circle at 5% 25%,rgba(185,156,255,.07),transparent 25%),var(--bg);color:var(--text)}
[data-testid=stHeader]{background:rgba(8,9,13,.78)} [data-testid=stSidebar]{background:linear-gradient(180deg,#0d0e14,#090a0f);border-right:1px solid var(--line)} [data-testid=stSidebar] *{color:#e9ebf2}
.block-container{max-width:1420px;padding-top:2rem;padding-bottom:4rem}
.main-title{font-size:clamp(2.1rem,4vw,4.1rem);line-height:1.02;letter-spacing:-.055em;font-weight:800;margin:0 0 .55rem;color:#fff}.subtitle{color:var(--muted);font-size:1.02rem;line-height:1.65;margin-bottom:1.8rem;max-width:760px}.eyebrow{color:var(--accent);text-transform:uppercase;letter-spacing:.16em;font-size:.72rem;font-weight:800;margin-bottom:.65rem}
.hero{overflow:hidden;border-radius:30px;padding:42px;margin-bottom:26px;background:radial-gradient(circle at 90% 20%,rgba(185,156,255,.24),transparent 30%),radial-gradient(circle at 65% 100%,rgba(124,92,255,.18),transparent 32%),linear-gradient(135deg,#171923,#0d0e14 68%);border:1px solid rgba(255,255,255,.1);box-shadow:0 30px 100px rgba(0,0,0,.35)}.hero-badge{display:inline-block;padding:7px 11px;border:1px solid rgba(185,156,255,.25);background:rgba(185,156,255,.08);border-radius:999px;color:#d9ccff;font-size:.72rem;font-weight:750;letter-spacing:.1em;text-transform:uppercase;margin-bottom:18px}.hero-title{font-size:clamp(2.5rem,5vw,5.2rem);line-height:.95;letter-spacing:-.065em;font-weight:850;max-width:820px;color:#fff}.hero-copy{color:#b3b7c5;max-width:650px;font-size:1rem;line-height:1.7;margin-top:18px}
.glass-card,.movie-card,.profile-box,.score-box{background:linear-gradient(145deg,rgba(24,26,36,.94),rgba(13,14,20,.94));border:1px solid var(--line);box-shadow:0 18px 60px rgba(0,0,0,.28);backdrop-filter:blur(18px)}.glass-card{border-radius:24px;padding:28px;margin:14px 0 24px}.movie-card{border-radius:22px;padding:22px;margin:14px 0;transition:.18s ease}.movie-card:hover{transform:translateY(-2px);border-color:rgba(185,156,255,.34);box-shadow:0 22px 70px rgba(0,0,0,.42)}.movie-rank{color:var(--accent);font-size:.75rem;font-weight:800;letter-spacing:.14em;text-transform:uppercase}.movie-title{font-size:1.35rem;font-weight:750;letter-spacing:-.02em;color:#fff;margin:2px 0 10px}.movie-meta{color:var(--muted);font-size:.86rem;margin-bottom:14px}.score-box{border-radius:15px;padding:13px 8px;text-align:center}.score-value{font-size:1.15rem;font-weight:800;color:#fff}.score-label{color:#8f95a5;font-size:.7rem;text-transform:uppercase;letter-spacing:.1em}.explanation{background:linear-gradient(135deg,rgba(124,92,255,.13),rgba(185,156,255,.05));border:1px solid rgba(185,156,255,.14);border-radius:14px;padding:14px 16px;margin:14px 0;color:#dfe1ea;line-height:1.55;font-size:.88rem}.metric-card{background:rgba(20,21,29,.78);border:1px solid var(--line);border-radius:18px;padding:18px 20px}.metric-number{color:#fff;font-size:1.65rem;font-weight:800}.metric-caption{color:#8f95a5;font-size:.72rem;text-transform:uppercase;letter-spacing:.12em}.pill{display:inline-block;padding:6px 10px;border-radius:999px;background:rgba(185,156,255,.1);border:1px solid rgba(185,156,255,.18);color:#d9ccff;font-size:.72rem;font-weight:700;margin:3px 4px 3px 0}

.poster-fallback{height:300px;border-radius:8px;background:linear-gradient(145deg,#29213d,#11131a);display:flex;flex-direction:column;align-items:center;justify-content:center;color:#c7b5ff;font-size:2rem;text-align:center;padding:18px;box-sizing:border-box;border:1px solid rgba(255,255,255,.08)}.poster-fallback span{font-size:.85rem;line-height:1.3;color:#f5f7fb;margin-top:12px}
.netflix-title{font-size:.88rem;font-weight:750;color:#fff;line-height:1.25;margin-top:8px;min-height:2.25em;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.netflix-score{font-size:.73rem;font-weight:850;color:#c7b5ff;letter-spacing:.04em;margin-top:5px;margin-bottom:5px}
.stButton>button{min-height:44px;border-radius:12px!important;border:1px solid rgba(255,255,255,.1)!important;background:rgba(255,255,255,.045)!important;color:#f5f7fb!important;font-weight:700!important;transition:.16s ease!important;box-shadow:none!important}.stButton>button:hover{border-color:rgba(185,156,255,.45)!important;background:rgba(185,156,255,.11)!important;transform:translateY(-1px)}.stButton>button[kind=primary]{background:linear-gradient(135deg,#9f82ff,#6e51e8)!important;border-color:transparent!important;color:white!important;box-shadow:0 10px 28px rgba(124,92,255,.25)!important}.stButton>button[kind=primary]:hover{filter:brightness(1.08)}
[data-testid=stSidebar] 
.poster-fallback{height:300px;border-radius:8px;background:linear-gradient(145deg,#29213d,#11131a);display:flex;flex-direction:column;align-items:center;justify-content:center;color:#c7b5ff;font-size:2rem;text-align:center;padding:18px;box-sizing:border-box;border:1px solid rgba(255,255,255,.08)}.poster-fallback span{font-size:.85rem;line-height:1.3;color:#f5f7fb;margin-top:12px}
.netflix-title{font-size:.88rem;font-weight:750;color:#fff;line-height:1.25;margin-top:8px;min-height:2.25em;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.netflix-score{font-size:.73rem;font-weight:850;color:#c7b5ff;letter-spacing:.04em;margin-top:5px;margin-bottom:5px}
.stButton>button{text-align:left!important;justify-content:flex-start!important;background:transparent!important;border-color:transparent!important}.stProgress>div>div>div>div{background:linear-gradient(90deg,#7c5cff,#c7b5ff)!important}[data-testid=stAlert]{border-radius:15px!important;border:1px solid var(--line)!important;background:rgba(20,21,29,.8)!important}#MainMenu{visibility:hidden}footer{visibility:hidden}
</style>""",unsafe_allow_html=True)

# SESSION STATE
# ============================================================
if "page" not in st.session_state:
    st.session_state.page = "Home"

if "personality_profile" not in st.session_state:
    st.session_state.personality_profile = None

if "feedback" not in st.session_state:
    st.session_state.feedback = {}

# ============================================================
# LOAD DATA / MODELS
# ============================================================
@st.cache_data
def load_movies():
    return pd.read_csv(MOVIE_FILE)


@st.cache_data
def load_demo_candidates():
    df = pd.read_csv(RANKING_FILE)

    # A4.3 may store the MovieLens identifier as movieId.
    # Normalize it once so the rest of the app consistently uses movie_id.
    if "movie_id" not in df.columns:
        if "movieId" in df.columns:
            df = df.rename(columns={"movieId": "movie_id"})
        elif "MovieID" in df.columns:
            df = df.rename(columns={"MovieID": "movie_id"})

    required = [
        "movie_id",
        "title",
        "content_score",
        "cf_score",
        "hybrid_score",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns in ranking file: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    df["movie_id"] = pd.to_numeric(df["movie_id"], errors="coerce")
    df = df.dropna(subset=["movie_id"]).copy()
    df["movie_id"] = df["movie_id"].astype(int)

    return df


@st.cache_data
def load_links():
    df = pd.read_csv(LINKS_FILE)
    if "movieId" in df.columns and "movie_id" not in df.columns:
        df = df.rename(columns={"movieId": "movie_id"})

    df["movie_id"] = pd.to_numeric(df["movie_id"], errors="coerce")
    if "tmdbId" in df.columns:
        df["tmdbId"] = pd.to_numeric(df["tmdbId"], errors="coerce")
    else:
        df["tmdbId"] = np.nan

    if "imdbId" in df.columns:
        df["imdbId"] = pd.to_numeric(df["imdbId"], errors="coerce")
    else:
        df["imdbId"] = np.nan

    return df[["movie_id", "tmdbId", "imdbId"]].dropna(subset=["movie_id"]).copy()


@st.cache_data
def load_pca_features():
    df = pd.read_csv(PCA_FEATURE_FILE)

    # The stored artifact uses movie_id. This also handles movieId if
    # an older generated file is encountered.
    if "movieId" in df.columns and "movie_id" not in df.columns:
        df = df.rename(columns={"movieId": "movie_id"})
    elif "MovieID" in df.columns and "movie_id" not in df.columns:
        df = df.rename(columns={"MovieID": "movie_id"})

    if "movie_id" not in df.columns:
        raise ValueError(
            "Movie Genome PCA file has no movie ID column. "
            f"Available columns: {list(df.columns)}"
        )

    df["movie_id"] = pd.to_numeric(df["movie_id"], errors="coerce")
    df = df.dropna(subset=["movie_id"]).copy()
    df["movie_id"] = df["movie_id"].astype(int)

    return df


@st.cache_resource
def load_personality_model():
    """Load the model locally, or fetch the public GitHub Release asset.

    The model is intentionally kept out of normal Git history because it is
    approximately 299 MB, above GitHub's regular per-file limit. Local runs
    continue to use the model in the project's models/ directory.
    """
    os.makedirs(os.path.dirname(PERSONALITY_MODEL_FILE), exist_ok=True)

    if not os.path.isfile(PERSONALITY_MODEL_FILE):
        temp_model_file = PERSONALITY_MODEL_FILE + ".download"

        try:
            with st.spinner("Downloading the trained personality model (first launch only)..."):
                with requests.get(
                    PERSONALITY_MODEL_URL,
                    stream=True,
                    allow_redirects=True,
                    timeout=(30, 300),
                    headers={"User-Agent": "CinePersona-Streamlit-App/1.0"},
                ) as response:
                    response.raise_for_status()

                    content_length = response.headers.get("Content-Length")
                    total_bytes = int(content_length) if content_length and content_length.isdigit() else None
                    downloaded_bytes = 0
                    progress = st.progress(0.0, text="Downloading trained model...")

                    with open(temp_model_file, "wb") as model_file:
                        for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                            if not chunk:
                                continue
                            model_file.write(chunk)
                            downloaded_bytes += len(chunk)
                            if total_bytes:
                                fraction = min(downloaded_bytes / total_bytes, 1.0)
                                progress.progress(
                                    fraction,
                                    text=f"Downloading trained model... {fraction:.0%}",
                                )

                    progress.empty()

            if not os.path.isfile(temp_model_file) or os.path.getsize(temp_model_file) == 0:
                raise RuntimeError("The downloaded personality model is empty.")

            # Rename only after the download completes, so an interrupted
            # download cannot leave a partial file at the final model path.
            os.replace(temp_model_file, PERSONALITY_MODEL_FILE)

        except Exception as download_error:
            if os.path.exists(temp_model_file):
                try:
                    os.remove(temp_model_file)
                except OSError:
                    pass
            raise RuntimeError(
                "Could not download the trained personality model from the "
                "GitHub Release. Check that the v1.0.0 release is public and "
                "contains final_personality_genome_model.pkl."
            ) from download_error

    with open(PERSONALITY_MODEL_FILE, "rb") as f:
        return pickle.load(f)


try:
    movies_df = load_movies()
    demo_candidates = load_demo_candidates()
    pca_df = load_pca_features()
    links_df = load_links()
    personality_bundle = load_personality_model()

    personality_model = personality_bundle["model"]
    feature_columns = personality_bundle["feature_columns"]
    trait_columns = personality_bundle["trait_columns"]
    pca_columns = personality_bundle["pca_columns"]

except Exception as e:
    st.error("The application could not load one or more project artifacts.")
    st.exception(e)
    st.stop()

# ============================================================
# PERSONALITY QUESTIONNAIRE
# ============================================================
QUESTIONS = {
    "Openness": [
        "I enjoy exploring new ideas and unusual perspectives.",
        "I like trying new experiences rather than following familiar routines.",
        "I am curious about art, creativity, or imaginative subjects.",
    ],
    "Agreeableness": [
        "I usually consider other people's feelings before making decisions.",
        "I prefer cooperation and harmony when working with others.",
        "I am generally understanding when people have different opinions.",
    ],
    "Emotional Stability": [
        "I remain calm when situations become stressful.",
        "I recover quickly after an upsetting experience.",
        "I usually feel emotionally balanced during difficult situations.",
    ],
    "Conscientiousness": [
        "I like planning tasks before I start them.",
        "I usually complete tasks carefully and on time.",
        "I prefer organized and structured work.",
    ],
    "Extraversion": [
        "I enjoy social activities and interacting with other people.",
        "I feel comfortable expressing myself in groups.",
        "I usually enjoy energetic and lively environments.",
    ],
}

TRAIT_TO_DATASET = {
    "Openness": "openness",
    "Agreeableness": "agreeableness",
    "Emotional Stability": "emotional_stability",
    "Conscientiousness": "conscientiousness",
    "Extraversion": "extraversion",
}


def calculate_profile(answers):
    profile = {}
    for trait, values in answers.items():
        profile[TRAIT_TO_DATASET[trait]] = float(np.mean(values))
    return profile


def personality_predictions(profile, candidate_movie_ids):
    """
    Dynamically score the current questionnaire personality profile
    against the exact 55-feature representation used by the final
    personality model:
        5 Big Five traits + 50 Genome PCA features.
    """
    candidate_movie_ids = [int(x) for x in candidate_movie_ids]

    pca_lookup = pca_df.set_index("movie_id")

    rows = []
    valid_ids = []

    for movie_id in candidate_movie_ids:
        if movie_id not in pca_lookup.index:
            continue

        pca_values = pca_lookup.loc[movie_id, pca_columns]

        if isinstance(pca_values, pd.DataFrame):
            pca_values = pca_values.iloc[0]

        row = {
            "openness": profile["openness"],
            "agreeableness": profile["agreeableness"],
            "emotional_stability": profile["emotional_stability"],
            "conscientiousness": profile["conscientiousness"],
            "extraversion": profile["extraversion"],
        }

        for col in pca_columns:
            row[col] = float(pca_values[col])

        rows.append([row[c] for c in feature_columns])
        valid_ids.append(movie_id)

    if not rows:
        return pd.DataFrame(columns=["movie_id", "personality_raw", "personality_score"])

    X = np.asarray(rows, dtype=float)
    predicted = personality_model.predict(X)

    result = pd.DataFrame(
        {
            "movie_id": valid_ids,
            "personality_raw": predicted,
        }
    )

    # Normalize the personality preference signal across the current
    # candidate pool so it is compatible with the 0-1 ranking signals
    # used by the validated integration.
    lo = result["personality_raw"].min()
    hi = result["personality_raw"].max()

    if hi > lo:
        result["personality_score"] = (
            result["personality_raw"] - lo
        ) / (hi - lo)
    else:
        result["personality_score"] = 0.5

    return result


def create_explanation(row):
    content = float(row["content_score"])
    cf = float(row["cf_score"])
    hybrid = float(row["hybrid_score"])
    personality = float(row["personality_score"])
    final = float(row["final_score"])

    # Explain the final ranking using the actual validated weighting:
    # Final = 0.4 * Hybrid + 0.6 * Personality
    hybrid_contribution = 0.4 * hybrid
    personality_contribution = 0.6 * personality

    if personality_contribution > hybrid_contribution:
        reason = (
            f"a strong personality-model preference for the current Big Five profile "
            f"(personality score {personality:.3f}), supported by the behavioral "
            f"hybrid score ({hybrid:.3f})"
        )
    elif hybrid_contribution > personality_contribution:
        reason = (
            f"a strong behavioral hybrid score ({hybrid:.3f}), supported by the "
            f"personality preference score ({personality:.3f})"
        )
    else:
        reason = (
            f"a balanced contribution from the behavioral hybrid score ({hybrid:.3f}) "
            f"and personality preference score ({personality:.3f})"
        )

    feedback_adjustment = float(row.get("feedback_adjustment", 0.0))
    feedback_reason = str(row.get("feedback_reason", ""))

    feedback_text = ""
    if feedback_adjustment > 0.005:
        feedback_text = (
            f" It was also boosted by your previous likes "
            f"({feedback_adjustment:+.3f})."
        )
    elif feedback_adjustment < -0.005:
        feedback_text = (
            f" Its score was reduced based on your previous 'Not for me' feedback "
            f"({feedback_adjustment:+.3f})."
        )

    return (
        f"Recommended because it has {reason}. "
        f"Content: {content:.3f}, Collaborative: {cf:.3f}, "
        f"Hybrid: {hybrid:.3f}, Personality: {personality:.3f}. "
        f"Final ranking score: {final:.3f}.{feedback_text}"
    )


def _normalize_movie_id_column(df):
    """Normalize common MovieLens ID column names."""
    df = df.copy()
    if "movie_id" not in df.columns:
        if "movieId" in df.columns:
            df = df.rename(columns={"movieId": "movie_id"})
        elif "MovieID" in df.columns:
            df = df.rename(columns={"MovieID": "movie_id"})
    if "movie_id" in df.columns:
        df["movie_id"] = pd.to_numeric(df["movie_id"], errors="coerce")
    return df


def _movie_genres(movie_id):
    """Return the genre set for a MovieLens movie ID."""
    df = _normalize_movie_id_column(movies_df)
    if "movie_id" not in df.columns or "genres" not in df.columns:
        return set()

    match = df[df["movie_id"] == int(movie_id)]
    if match.empty:
        return set()

    genres = str(match.iloc[0]["genres"])
    if not genres or genres == "nan":
        return set()

    return {g.strip() for g in genres.split("|") if g.strip() and g.strip() != "(no genres listed)"}


def _feedback_signals():
    """
    Build session-level preference signals from explicit feedback.

    Likes increase the relevance of movies sharing genres with liked movies.
    'Not for me' decreases the relevance of movies sharing genres with disliked
    movies. This is a lightweight delayed-feedback adaptation layer; it does
    not retrain the ML models.
    """
    liked_genres = []
    disliked_genres = []

    for movie_id, feedback in st.session_state.feedback.items():
        genres = _movie_genres(movie_id)
        if feedback == "Like":
            liked_genres.extend(genres)
        elif feedback == "Not for me":
            disliked_genres.extend(genres)

    return liked_genres, disliked_genres


def apply_feedback_adaptation(result):
    """
    Apply a small post-ranking feedback adjustment.

    The validated research ranking remains:
        BaseFinal = 0.4 * Hybrid + 0.6 * Personality

    Feedback is intentionally kept as a separate session-level adaptation
    layer so it does not alter the reported offline validation metrics.
    """
    result = result.copy()

    liked_genres, disliked_genres = _feedback_signals()

    liked_counts = pd.Series(liked_genres).value_counts() if liked_genres else pd.Series(dtype=float)
    disliked_counts = pd.Series(disliked_genres).value_counts() if disliked_genres else pd.Series(dtype=float)

    liked_total = max(len(liked_genres), 1)
    disliked_total = max(len(disliked_genres), 1)

    adjustments = []
    feedback_reasons = []

    for movie_id in result["movie_id"]:
        genres = _movie_genres(movie_id)

        like_overlap = sum(liked_counts.get(g, 0) for g in genres) / liked_total
        dislike_overlap = sum(disliked_counts.get(g, 0) for g in genres) / disliked_total

        # Small, bounded session-level adaptation.
        adjustment = 0.10 * like_overlap - 0.12 * dislike_overlap
        adjustment = float(np.clip(adjustment, -0.12, 0.10))
        adjustments.append(adjustment)

        if adjustment > 0.005:
            feedback_reasons.append("boosted by your previous likes")
        elif adjustment < -0.005:
            feedback_reasons.append("reduced based on your previous 'Not for me' feedback")
        else:
            feedback_reasons.append("no direct feedback adjustment")

    result["feedback_adjustment"] = adjustments
    result["feedback_reason"] = feedback_reasons

    result["base_final_score"] = result["final_score"]
    result["final_score"] = np.clip(
        result["base_final_score"] + result["feedback_adjustment"],
        0.0,
        1.0,
    )

    return result


def build_recommendations(profile):
    # A4.3 supplies the validated candidate union and its behavioral
    # content/CF scores for the demonstration MovieLens user.
    base = demo_candidates.copy()

    personality_scores = personality_predictions(
        profile,
        base["movie_id"].tolist(),
    )

    # A4.3 already contains an offline/demo personality_score column.
    # Remove that old value before merging the dynamically calculated
    # questionnaire-based personality score. Otherwise pandas creates
    # personality_score_x / personality_score_y and the ranking code
    # cannot find the intended personality_score column.
    base = base.drop(
        columns=["personality_score", "personality_raw", "final_score"],
        errors="ignore",
    )

    result = base.merge(personality_scores, on="movie_id", how="inner")

    # Validated integration weights:
    # Hybrid = 0.5 Content + 0.5 CF
    # Final = 0.4 Hybrid + 0.6 Personality
    result["hybrid_score"] = (
        0.5 * result["content_score"] + 0.5 * result["cf_score"]
    )

    if "personality_score" not in result.columns:
        raise ValueError(
            "Dynamic personality scoring failed. "
            f"Available columns: {list(result.columns)}"
        )

    result["final_score"] = (
        0.4 * result["hybrid_score"]
        + 0.6 * result["personality_score"]
    )

    # Apply explicit user feedback as a separate session-level adaptation
    # layer after the validated ML ranking.
    result = apply_feedback_adaptation(result)

    result["explanation"] = result.apply(create_explanation, axis=1)

    result = result.sort_values(
        "final_score", ascending=False
    ).reset_index(drop=True)

    return result


def personality_archetype(profile):
    """
    Simple descriptive archetype for the UI.
    This is a Big Five-derived presentation label, not an MBTI type.
    """
    high = {k for k, v in profile.items() if v >= 5.0}

    if "openness" in high and "extraversion" in high:
        return "Curious Explorer"
    if "conscientiousness" in high and "agreeableness" in high:
        return "Balanced Planner"
    if "openness" in high and "agreeableness" in high:
        return "Empathetic Explorer"
    if "conscientiousness" in high:
        return "Thoughtful Planner"
    if "extraversion" in high:
        return "Social Explorer"
    return "Balanced Viewer"


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown('<div style="font-size:1.35rem;font-weight:850;letter-spacing:-.03em;">🎬 CinePersona</div><div style="color:#8f95a5;font-size:.72rem;letter-spacing:.11em;text-transform:uppercase;margin:5px 0 22px;">AI Movie Discovery</div>',unsafe_allow_html=True)
    if st.button("⌂   Home",use_container_width=True): st.session_state.page="Home"
    if st.button("◈   Personality Profile",use_container_width=True): st.session_state.page="Personality Profile"
    if st.button("✦   Recommendations",use_container_width=True): st.session_state.page="Recommendations"
    if st.button("◎   How It Works",use_container_width=True): st.session_state.page="How It Works"
    st.markdown('<div style="margin-top:26px;padding:14px;border:1px solid rgba(255,255,255,.08);border-radius:14px;background:rgba(255,255,255,.025);"><div style="font-size:.7rem;color:#9da3b4;text-transform:uppercase;letter-spacing:.1em;">Powered by</div><div style="font-size:.83rem;color:#e8eaf0;margin-top:4px;">TF-IDF · SVD · Big Five · Genome PCA</div></div>',unsafe_allow_html=True)

# HOME
# ============================================================
if st.session_state.page == "Home":
    st.markdown(
        '<div class="hero"><div class="hero-badge">PERSONALIZED MOVIE DISCOVERY</div><div class="hero-title">Recommendations<br>built around you.</div><div class="hero-copy">Discover movies through a hybrid of behavioral signals and your Big Five personality profile — with every recommendation explained.</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    for col,label,value in zip([c1,c2,c3,c4],["Movies","Candidates","Hybrid Weight","Personality"],[f"{len(movies_df):,}",f"{len(demo_candidates):,}","40%","60%"]):
        with col: st.markdown(f'<div class="metric-card"><div class="metric-number">{value}</div><div class="metric-caption">{label}</div></div>',unsafe_allow_html=True)
    st.markdown('<div class="glass-card"><div class="eyebrow">THE EXPERIENCE</div><h2 style="margin:0;color:#fff;">Your taste, translated into a ranking.</h2><p style="color:#9da3b4;line-height:1.7;">Take a quick personality profile. The trained model scores candidate movies for your profile, then combines that signal with content and collaborative recommendations.</p><span class="pill">Big Five</span><span class="pill">TF-IDF</span><span class="pill">SVD</span><span class="pill">Genome PCA</span><span class="pill">Explainable AI</span></div>',unsafe_allow_html=True)
    if st.button("✦  Build My Personalized Profile",type="primary",use_container_width=True):
        st.session_state.page="Personality Profile"; st.rerun()

    
    st.markdown("### 🧠 Personalization Pipeline")
    st.write(
        """
        The prototype combines behavioral recommendation signals with a
        personality-aware preference model. The questionnaire produces a
        Big Five profile, which is then passed directly into the trained
        personality model to dynamically re-rank the recommendation candidates.
        """
    )

    st.info(
        "Start with **Personality Profile**. Your answers will now directly "
        "change the personality scores and final movie ranking."
    )

# ============================================================
# PERSONALITY PROFILE
# ============================================================
elif st.session_state.page == "Personality Profile":
    st.markdown(
        '<div class="eyebrow">STEP 01 · PERSONALIZATION</div><div class="main-title">Tell us what feels like you.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="subtitle">Answer 15 quick statements. There are no right answers — your responses shape the personality signal used to rank your movies.</div>',
        unsafe_allow_html=True,
    )

    answers = {}

    for trait, questions in QUESTIONS.items():
        st.markdown(f"### {trait}")

        values = []
        for i, question in enumerate(questions):
            values.append(
                st.slider(
                    question,
                    min_value=1,
                    max_value=7,
                    value=4,
                    key=f"{trait}_{i}",
                )
            )
        answers[trait] = values

    if st.button(
        "✦  Reveal My Movie Personality",
        type="primary",
        use_container_width=True,
    ):
        profile = calculate_profile(answers)
        st.session_state.personality_profile = profile
        st.session_state.recommendations = build_recommendations(profile)
        st.session_state.page = "Recommendations"
        st.rerun()

# ============================================================
# RECOMMENDATIONS
# ============================================================
elif st.session_state.page == "Recommendations":
    st.markdown(
        '<div class="eyebrow">STEP 02 · YOUR RESULTS</div><div class="main-title">Movies that feel like you.</div>',
        unsafe_allow_html=True,
    )

    profile = st.session_state.personality_profile

    if profile is None:
        st.warning("Please complete the Personality Profile first.")
        if st.button("Go to Personality Profile", type="primary"):
            st.session_state.page = "Personality Profile"
            st.rerun()
        st.stop()

    # Always rebuild from the current profile so the page is genuinely dynamic.
    recommendations = build_recommendations(profile)
    st.session_state.recommendations = recommendations

    st.markdown("### 🧠 Your Personality Profile")

    profile_items = [
        ("Openness", profile["openness"]),
        ("Agreeableness", profile["agreeableness"]),
        ("Emotional Stability", profile["emotional_stability"]),
        ("Conscientiousness", profile["conscientiousness"]),
        ("Extraversion", profile["extraversion"]),
    ]

    cols = st.columns(5)
    for col, (label, value) in zip(cols, profile_items):
        with col:
            st.markdown(f"**{label}**")
            st.metric("", f"{value:.1f}/7")
            st.progress(min(max(value / 7.0, 0.0), 1.0))

    st.markdown(
        f"**Profile style:** {personality_archetype(profile)}  \n"
        "*This is a Big Five-derived descriptive label, not an MBTI classification.*"
    )

    st.markdown("---")

    st.markdown("### 🎯 Personality-Aware Recommendations")
    st.caption(
        "Ranking configuration: 40% Hybrid Recommendation + 60% Personality Preference"
    )

    st.info(
        "Behavioral candidate scores come from the validated A4.3 demonstration "
        "candidate pool for MovieLens User 1. The personality scores below are "
        "recalculated from your questionnaire profile using the final personality model."
    )

    feedback_count = len(st.session_state.feedback)
    if feedback_count:
        likes = sum(v == "Like" for v in st.session_state.feedback.values())
        dislikes = sum(v == "Not for me" for v in st.session_state.feedback.values())
        st.success(
            f"🔄 Feedback adaptation active: {likes} liked, {dislikes} marked 'Not for me'. "
            "Future rankings now apply a small genre-preference adjustment."
        )
    else:
        st.caption(
            "💬 Give a few Like / Not for me responses to demonstrate the "
            "delayed-feedback adaptation layer."
        )

    top_n = min(10, len(recommendations))

    for idx in range(top_n):
        row = recommendations.iloc[idx]
        movie_id = int(row["movie_id"])

        st.markdown('<div class="movie-card">', unsafe_allow_html=True)

        left, right = st.columns([1, 5])

        with left:
            st.markdown(f'<div class="movie-rank">#{idx + 1} MATCH</div><div style="font-size:2rem;font-weight:850;color:#fff;margin-top:7px;">{row["final_score"]:.0%}</div><div style="color:#8f95a5;font-size:.7rem;text-transform:uppercase;letter-spacing:.1em;">match score</div>',unsafe_allow_html=True)

        with right:
            st.markdown(f"### {row['title']}")

            s1, s2, s3, s4 = st.columns(4)

            with s1:
                st.markdown(f'<div class="score-box"><div class="score-label">Content</div><div class="score-value">{row["content_score"]:.3f}</div></div>',unsafe_allow_html=True)

            with s2:
                st.markdown(f'<div class="score-box"><div class="score-label">Collaborative</div><div class="score-value">{row["cf_score"]:.3f}</div></div>',unsafe_allow_html=True)

            with s3:
                st.markdown(f'<div class="score-box"><div class="score-label">Hybrid</div><div class="score-value">{row["hybrid_score"]:.3f}</div></div>',unsafe_allow_html=True)

            with s4:
                st.markdown(f'<div class="score-box"><div class="score-label">Personality</div><div class="score-value">{row["personality_score"]:.3f}</div></div>',unsafe_allow_html=True)

            st.markdown(
                f'<div class="explanation">💡 {row["explanation"]}</div>',
                unsafe_allow_html=True,
            )

            b1, b2 = st.columns(2)

            with b1:
                if st.button("♡  Like this", key=f"like_{movie_id}_{idx}", use_container_width=True):
                    st.session_state.feedback[movie_id] = "Like"
                    st.toast("Liked — future recommendations will adapt.")
                    st.rerun()

            with b2:
                if st.button("×  Not for me", key=f"dislike_{movie_id}_{idx}", use_container_width=True):
                    st.session_state.feedback[movie_id] = "Not for me"
                    st.toast("Got it — future recommendations will adapt.")
                    st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

    # Simple Netflix-style movie home after recommendations.
    if st.button("🎬  Continue to Movie Home", type="primary", use_container_width=True):
        st.session_state.page = "Movie Home"
        st.rerun()

# ============================================================
# MOVIE HOME
# ============================================================
elif st.session_state.page == "Movie Home":
    recommendations = st.session_state.get("recommendations")

    st.markdown(
        '<div class="eyebrow">YOUR PERSONALIZED HOME</div>'
        '<div class="main-title">Movies picked for you.</div>'
        '<div class="subtitle">Your personality-aware picks, shown with the likability score that matters to you.</div>',
        unsafe_allow_html=True,
    )

    if recommendations is None or recommendations.empty:
        st.info("Complete the Personality Profile first to get your personalized movies.")
        if st.button("Go to Personality Profile", type="primary"):
            st.session_state.page = "Personality Profile"
            st.rerun()
        st.stop()

    # ------------------------------------------------------------
    # Reliable poster loader.
    # MovieLens links.csv contains IMDb IDs, so we use the public
    # Cinemeta/MetaHub artwork CDN first instead of relying on TMDB
    # hot-linking. Images are downloaded by Streamlit and then displayed
    # locally in the app, which avoids the broken-image issue in the browser.
    # ------------------------------------------------------------
    poster_lookup = links_df.set_index("movie_id").to_dict("index")

    @st.cache_data(show_spinner=False, ttl=86400)
    def download_poster(movie_id):
        info = poster_lookup.get(int(movie_id), {})

        imdb_id = info.get("imdbId")
        tmdb_id = info.get("tmdbId")

        urls = []

        # MovieLens stores IMDb IDs without the tt prefix.
        if pd.notna(imdb_id):
            imdb_key = f"tt{int(imdb_id):07d}"
            urls.append(f"https://images.metahub.space/poster/medium/{imdb_key}/img")
            urls.append(f"https://images.metahub.space/poster/small/{imdb_key}/img")

        if pd.notna(tmdb_id):
            urls.append(f"https://image.tmdb.org/t/p/w500/{int(tmdb_id)}.jpg")

        for url in urls:
            try:
                response = requests.get(
                    url,
                    timeout=6,
                    headers={"User-Agent": "Mozilla/5.0 CinePersona/1.0"},
                )
                content_type = response.headers.get("content-type", "")
                if response.ok and len(response.content) > 500 and "image" in content_type.lower():
                    return response.content
            except Exception:
                continue

        return None

    def render_movie_shelf(section_title, movie_df):
        if movie_df.empty:
            return

        st.markdown(f"### {section_title}")

        movies = list(movie_df.itertuples(index=False))
        for row_start in range(0, len(movies), 6):
            row_movies = movies[row_start:row_start + 6]
            cols = st.columns(6)

            for col, row in zip(cols, row_movies):
                with col:
                    poster_bytes = download_poster(row.movie_id)

                    if poster_bytes:
                        st.image(poster_bytes, use_container_width=True)
                    else:
                        # Guaranteed visual fallback if an external artwork
                        # source is temporarily unavailable.
                        safe_title = str(row.title).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                        st.markdown(
                            f'<div class="poster-fallback"><div>🎬</div><span>{safe_title}</span></div>',
                            unsafe_allow_html=True,
                        )

                    score = float(row.final_score)
                    title = str(row.title)

                    st.markdown(
                        f'<div class="netflix-title">{title}</div>'
                        f'<div class="netflix-score">♥ LIKABILITY {score:.0%}</div>',
                        unsafe_allow_html=True,
                    )

            st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    # 36 movies total: 6 strongest picks + 30 additional personalized picks.
    top_movies = recommendations.head(6).reset_index(drop=True)
    more_movies = recommendations.iloc[6:36].reset_index(drop=True)

    render_movie_shelf("✦ Top Picks For You", top_movies)
    render_movie_shelf("More You Might Like", more_movies)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("← Back to Recommendations", use_container_width=True):
        st.session_state.page = "Recommendations"
        st.rerun()

# ============================================================
# HOW IT WORKS
# ============================================================
elif st.session_state.page == "How It Works":
    st.markdown(
        '<div class="eyebrow">THE TECHNOLOGY</div><div class="main-title">How your recommendations are built.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### 1. Personality Questionnaire")
    st.write(
        "The questionnaire estimates five Big Five personality dimensions: "
        "Openness, Agreeableness, Emotional Stability, Conscientiousness, and Extraversion."
    )

    st.markdown("### 2. Personality Model")
    st.write(
        "The trained Random Forest personality model uses the five personality "
        "traits together with 50 Genome-PCA movie features."
    )

    st.markdown("### 3. Behavioral Recommendation")
    st.write(
        "The integrated demonstration uses content-based TF-IDF similarity and "
        "SVD collaborative filtering to form the behavioral recommendation signal."
    )

    st.markdown("### 4. Validated Re-ranking")
    st.latex(
        r"\mathrm{Hybrid}=0.5(\mathrm{Content})+0.5(\mathrm{CF})"
    )
    st.latex(
        r"\mathrm{Final}=0.4(\mathrm{Hybrid})+0.6(\mathrm{Personality})"
    )

    st.markdown("### 5. Explainability")
    st.write(
        "Each recommendation displays the component scores and identifies the "
        "dominant signal contributing to the recommendation."
    )

    st.markdown("### ⚠️ Research Prototype Note")
    st.write(
        "The current prototype demonstrates the personality-aware ranking component "
        "within the selected delayed-feedback recommendation context. It does not "
        "claim to implement a contextual-bandit learning algorithm."
    )

    st.write(
        "The MovieLens behavioral user and Personality-2018 profile used in the "
        "offline integration demonstration are independent datasets; they are not "
        "claimed to represent the same real person."
    )