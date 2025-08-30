import streamlit as st
import pandas as pd
import joblib, json
from difflib import get_close_matches
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

st.set_page_config(page_title="📚 Book Recommender", page_icon="📚", layout="wide")
st.title("📚 Book Recommendation System (Content-Based)")

@st.cache_resource
def load_assets():
    books = pd.read_csv("books_index.csv")
    tfidf = joblib.load("tfidf.pkl")
    # Optional demo NN for fast startup on large catalogs
    nn = None
    meta = None
    try:
        nn = joblib.load("nn_demo.joblib")
        with open("nn_demo_meta.json","r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        pass
    return books, tfidf, nn, meta

books, tfidf, nn_demo, nn_meta = load_assets()

st.markdown("""
This app suggests books **similar** to a selected title using **content-based** recommendations.
It analyzes descriptions & genres via TF‑IDF and finds nearest neighbors with cosine distance.
""")

# Sidebar controls
st.sidebar.header("Settings")
mode = st.sidebar.radio("Compute mode", ["Fast demo (≤10k)", "Full rebuild"], index=0,
                        help="Fast demo uses a prebuilt NN on the first 10k items. Full rebuild fits neighbors on all books (slower on large catalogs).")
n_suggestions = st.sidebar.slider("Number of recommendations", 5, 30, 10, 1)
max_features = st.sidebar.selectbox("TF-IDF max features (rebuild only)", [3000, 5000, 8000, 12000], index=1)

# Title selection
titles = books["book_title"].astype(str).fillna("").tolist()
default_title = "Pride and Prejudice" if "Pride and Prejudice" in titles else titles[0] if titles else ""
title = st.selectbox("Choose a book title", options=titles, index=titles.index(default_title) if default_title in titles else 0)

def resolve_title(t):
    if t in titles:
        return t
    match = get_close_matches(t, titles, n=1, cutoff=0.6)
    if match:
        return match[0]
    raise ValueError(f"Title '{t}' not found.")

def recommend_books(title, n=10):
    t = resolve_title(title)
    row = books.index[books["book_title"] == t][0]
    # FAST DEMO: use prebuilt neighbors on the first 10k
    if mode == "Fast demo (≤10k)" and nn_demo is not None and nn_meta is not None:
        cap_ids = nn_meta["book_ids"]
        if row >= len(cap_ids):
            st.warning("Selected title is outside the 10k demo subset; switching to Full rebuild in-memory.")
        else:
            from scipy.sparse import csr_matrix
            sub = books.iloc[:len(cap_ids)]
            X_sub = tfidf.transform(sub["content"].fillna(""))
            distances, neighbors = nn_demo.kneighbors(X_sub[row], n_neighbors=n+1)
            idxs = neighbors.ravel()[1:n+1]
            return sub.iloc[idxs][["book_title","book_authors","genres"]].reset_index(drop=True)

    # FULL REBUILD: transform all, then fit NN on-the-fly
    tfidf_rebuild = TfidfVectorizer(stop_words="english", max_features=max_features)
    X_all = tfidf_rebuild.fit_transform(books["content"].fillna(""))
    nn = NearestNeighbors(n_neighbors=n+1, metric="cosine", algorithm="brute").fit(X_all)
    distances, neighbors = nn.kneighbors(X_all[row], n_neighbors=n+1)
    idxs = neighbors.ravel()[1:n+1]
    return books.iloc[idxs][["book_title","book_authors","genres"]].reset_index(drop=True)

if st.button("🔍 Get Recommendations"):
    try:
        out = recommend_books(title, n=n_suggestions)
        st.subheader("Recommended Books")
        st.dataframe(out, use_container_width=True)
    except Exception as e:
        st.error(str(e))

st.caption("Tip: Use *Full rebuild* for full-catalog accuracy; use *Fast demo* for quicker results.")
