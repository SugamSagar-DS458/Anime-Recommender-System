"""
Anime Recommender - Streamlit UI
Content-based recommender built on genre + type similarity (TF-IDF + cosine),
with the same cleaning ideas as the notebook (missing values, log10 members).

Run:  streamlit run app.py
"""

import html
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# --------------------------------------------------------------------------
# Page config & styling
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="AniMatch - Anime Recommender",
    page_icon="🎌",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

.stApp {
    background: radial-gradient(circle at 15% 10%, #1b1442 0%, #0d0b1f 45%, #07060f 100%);
    color: #eae8ff;
}

/* Hero */
.hero {
    padding: 2.2rem 2.5rem;
    border-radius: 24px;
    background: linear-gradient(120deg, rgba(139,92,246,.35), rgba(236,72,153,.25), rgba(56,189,248,.25));
    border: 1px solid rgba(255,255,255,.12);
    box-shadow: 0 10px 40px rgba(124,58,237,.25);
    margin-bottom: 1.5rem;
}
.hero h1 {
    font-size: 2.8rem; font-weight: 800; margin: 0;
    background: linear-gradient(90deg, #fff, #c4b5fd, #f9a8d4);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { margin: .4rem 0 0; color: #d6d3f5; font-size: 1.05rem; }

/* KPI cards */
.kpi {
    background: rgba(255,255,255,.05);
    border: 1px solid rgba(255,255,255,.1);
    border-radius: 18px; padding: 1rem 1.2rem; text-align: center;
    backdrop-filter: blur(6px);
}
.kpi .v { font-size: 1.7rem; font-weight: 700; color: #c4b5fd; }
.kpi .l { font-size: .8rem; color: #a5a3c9; letter-spacing: .06em; text-transform: uppercase; }

/* Anime cards */
.card {
    background: linear-gradient(160deg, rgba(255,255,255,.07), rgba(255,255,255,.02));
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 20px; padding: 1.1rem 1.2rem; height: 100%;
    transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
    position: relative; overflow: hidden;
}
.card:hover {
    transform: translateY(-6px);
    box-shadow: 0 14px 34px rgba(139,92,246,.35);
    border-color: rgba(196,181,253,.6);
}
.card .rank {
    position: absolute; top: 10px; right: 14px;
    font-size: 2.2rem; font-weight: 800; color: rgba(255,255,255,.07);
}
.card .title { font-size: 1.05rem; font-weight: 600; color: #fff; margin-bottom: .5rem; padding-right: 2rem; }
.badge {
    display: inline-block; padding: .15rem .65rem; margin: 0 .3rem .35rem 0;
    border-radius: 999px; font-size: .72rem; font-weight: 500;
    background: rgba(139,92,246,.22); border: 1px solid rgba(139,92,246,.45); color: #ddd6fe;
}
.badge.type { background: rgba(236,72,153,.2); border-color: rgba(236,72,153,.5); color: #fbcfe8; }
.meta { display: flex; gap: 1rem; margin: .6rem 0 .5rem; font-size: .85rem; color: #c9c6ee; }
.match-wrap { background: rgba(255,255,255,.08); border-radius: 999px; height: 8px; overflow: hidden; }
.match-bar { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #8b5cf6, #ec4899); }
.match-label { font-size: .75rem; color: #a5a3c9; margin-top: .3rem; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: rgba(13,11,31,.9);
    border-right: 1px solid rgba(255,255,255,.08);
}

/* Tabs */
button[data-baseweb="tab"] { font-weight: 600; }

footer, #MainMenu { visibility: hidden; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Data + model
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading dataset...")
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["name"] = df["name"].astype(str).apply(html.unescape)  # fix &#039; etc.
    df["genre"] = df["genre"].fillna("Unknown")
    df["type"] = df["type"].fillna("Unknown")
    df["rating"] = df["rating"].fillna(df["rating"].median())
    df["episodes"] = pd.to_numeric(df["episodes"], errors="coerce")
    df["log_members"] = np.log10(df["members"] + 1)
    df = df.drop_duplicates(subset="name").reset_index(drop=True)
    # Text "soup" used for content similarity
    df["soup"] = (
        df["genre"].str.replace(" ", "_").str.replace(",_", " ")
        + " type_" + df["type"].str.replace(" ", "_")
    )
    return df


@st.cache_resource(show_spinner="Building similarity model...")
def build_model(df: pd.DataFrame):
    tfidf = TfidfVectorizer(token_pattern=r"[^ ]+")
    matrix = tfidf.fit_transform(df["soup"])
    return tfidf, matrix


def recommend(df, matrix, title, n=10, w_sim=0.7, w_rating=0.2, w_pop=0.1,
              types=None, min_rating=0.0):
    idx = df.index[df["name"] == title][0]
    sims = linear_kernel(matrix[idx], matrix).ravel()
    out = df.copy()
    out["similarity"] = sims
    # Blend similarity with quality & popularity (both normalised 0-1)
    r_norm = (out["rating"] - out["rating"].min()) / (out["rating"].max() - out["rating"].min())
    p_norm = (out["log_members"] - out["log_members"].min()) / (
        out["log_members"].max() - out["log_members"].min())
    out["score"] = w_sim * out["similarity"] + w_rating * r_norm + w_pop * p_norm
    out = out.drop(index=idx)
    if types:
        out = out[out["type"].isin(types)]
    out = out[out["rating"] >= min_rating]
    return out.sort_values("score", ascending=False).head(n)


def card_html(row, rank: int) -> str:
    genres = [g.strip() for g in row["genre"].split(",")][:5]
    badges = f'<span class="badge type">{html.escape(str(row["type"]))}</span>'
    badges += "".join(f'<span class="badge">{html.escape(g)}</span>' for g in genres)
    eps = "?" if pd.isna(row["episodes"]) else int(row["episodes"])
    match = max(0, min(100, row["similarity"] * 100))
    return f"""
    <div class="card">
        <div class="rank">#{rank}</div>
        <div class="title">{html.escape(row['name'])}</div>
        <div>{badges}</div>
        <div class="meta">
            <span>⭐ {row['rating']:.2f}</span>
            <span>📺 {eps} eps</span>
            <span>👥 {int(row['members']):,}</span>
        </div>
        <div class="match-wrap"><div class="match-bar" style="width:{match:.0f}%"></div></div>
        <div class="match-label">{match:.0f}% content match</div>
    </div>
    """


# --------------------------------------------------------------------------
# Load
# --------------------------------------------------------------------------
DATA_PATH = "anime.csv"
if not os.path.exists(DATA_PATH):
    up = st.sidebar.file_uploader("Upload anime.csv", type="csv")
    if up is None:
        st.warning("Place `anime.csv` next to app.py or upload it from the sidebar.")
        st.stop()
    DATA_PATH = up

df = load_data(DATA_PATH)
tfidf, matrix = build_model(df)

# --------------------------------------------------------------------------
# Hero + KPIs
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🎌 AniMatch</h1>
        <p>Pick an anime you love and discover similar titles using a content-based recommender.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
for col, val, label in [
    (k1, f"{len(df):,}", "Anime titles"),
    (k2, f"{df['rating'].mean():.2f}", "Avg rating"),
    (k3, f"{df['type'].nunique()}", "Formats"),
    (k4, f"{df['genre'].str.split(',').explode().str.strip().nunique()}", "Genres"),
]:
    col.markdown(f'<div class="kpi"><div class="v">{val}</div><div class="l">{label}</div></div>',
                 unsafe_allow_html=True)
st.write("")

# --------------------------------------------------------------------------
# Sidebar controls
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    n_recs = st.slider("Number of recommendations", 3, 24, 9)
    types_all = sorted(df["type"].unique())
    sel_types = st.multiselect("Format filter", types_all, default=[])
    min_rating = st.slider("Minimum rating", 0.0, 10.0, 6.0, 0.1)
    st.markdown("### Ranking weights")
    w_sim = st.slider("Genre similarity", 0.0, 1.0, 0.7, 0.05)
    w_rating = st.slider("Rating", 0.0, 1.0, 0.2, 0.05)
    w_pop = st.slider("Popularity (log members)", 0.0, 1.0, 0.1, 0.05)
    st.caption("Weights are blended into the final score.")

# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
tab_rec, tab_explore, tab_top = st.tabs(["🔮 Recommend", "📊 Explore data", "🏆 Top charts"])

# ---- Recommend ----
with tab_rec:
    names_sorted = df.sort_values("members", ascending=False)["name"].tolist()
    default_name = "Steins;Gate" if "Steins;Gate" in names_sorted else names_sorted[0]
    choice = st.selectbox("🔎 Search for an anime", names_sorted,
                          index=names_sorted.index(default_name))

    src = df[df["name"] == choice].iloc[0]
    st.markdown(
        f"""
        <div class="card" style="margin-bottom:1.2rem">
            <div class="title" style="font-size:1.3rem">{html.escape(src['name'])}</div>
            <div>{''.join(f'<span class="badge">{html.escape(g.strip())}</span>' for g in src['genre'].split(','))}</div>
            <div class="meta"><span>🎞 {src['type']}</span><span>⭐ {src['rating']:.2f}</span>
            <span>👥 {int(src['members']):,}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("✨ Get recommendations", type="primary", use_container_width=True):
        total = max(w_sim + w_rating + w_pop, 1e-9)
        recs = recommend(df, matrix, choice, n_recs, w_sim / total, w_rating / total,
                         w_pop / total, sel_types or None, min_rating)
        if recs.empty:
            st.info("No matches with these filters. Try lowering the minimum rating.")
        else:
            cols_per_row = 3
            rows = [recs.iloc[i:i + cols_per_row] for i in range(0, len(recs), cols_per_row)]
            rank = 1
            for chunk in rows:
                cols = st.columns(cols_per_row)
                for col, (_, r) in zip(cols, chunk.iterrows()):
                    col.markdown(card_html(r, rank), unsafe_allow_html=True)
                    rank += 1
                st.write("")

            fig = px.bar(
                recs.iloc[::-1], x="score", y="name", orientation="h",
                color="rating", color_continuous_scale="Purples",
                labels={"score": "Final score", "name": "", "rating": "Rating"},
                title="Recommendation scores",
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", height=420,
                              margin=dict(l=0, r=0, t=50, b=0))
            st.plotly_chart(fig, use_container_width=True)

# ---- Explore ----
with tab_explore:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(df, x="rating", nbins=30, title="Distribution of ratings",
                           color_discrete_sequence=["#8b5cf6"])
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        tc = df["type"].value_counts().reset_index()
        tc.columns = ["type", "count"]
        fig = px.pie(tc, names="type", values="count", hole=0.5, title="Anime by type",
                     color_discrete_sequence=px.colors.sequential.Purp_r)
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig = px.scatter(df.sample(min(3000, len(df)), random_state=1), x="log_members", y="rating",
                         color="type", opacity=0.6, hover_name="name",
                         title="Rating vs log10(members)",
                         labels={"log_members": "log10(members + 1)"})
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        g = (df["genre"].str.split(",").explode().str.strip()
             .value_counts().head(15).reset_index())
        g.columns = ["genre", "count"]
        fig = px.bar(g.iloc[::-1], x="count", y="genre", orientation="h",
                     title="Top 15 genres", color="count", color_continuous_scale="Magma")
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

# ---- Top charts ----
with tab_top:
    t1, t2 = st.columns(2)
    min_members = st.slider("Minimum members (filters out obscure titles)", 0, 100000, 10000, 1000)
    pool = df[df["members"] >= min_members]
    with t1:
        st.subheader("⭐ Highest rated")
        st.dataframe(pool.nlargest(15, "rating")[["name", "type", "rating", "members"]],
                     hide_index=True, use_container_width=True)
    with t2:
        st.subheader("🔥 Most popular")
        st.dataframe(pool.nlargest(15, "members")[["name", "type", "rating", "members"]],
                     hide_index=True, use_container_width=True)

st.caption("Built with Streamlit · TF-IDF genre/type similarity · cosine distance")