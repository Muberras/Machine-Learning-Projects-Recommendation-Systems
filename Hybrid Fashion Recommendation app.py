import streamlit as st
import pandas as pd
import numpy as np
import json, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

st.set_page_config(page_title="👗 Fashion Hybrid Recommender", page_icon="🛍️", layout="wide")
st.title("👗 Fashion Hybrid Recommender (Content + Collaborative)")

@st.cache_resource
def load_assets():
    products = pd.read_csv("fashion_products_index.csv")
    tfidf = joblib.load("tfidf_fashion.pkl")
    nn = joblib.load("nn_fashion.joblib")
    user_factors = np.load("user_factors.npy")
    item_factors = np.load("item_factors.npy")
    with open("mappings_fashion.json","r", encoding="utf-8") as f:
        meta = json.load(f)
    return products, tfidf, nn, user_factors, item_factors, meta

products, tfidf, nn, user_factors, item_factors, meta = load_assets()

# Build selectors
product_titles = products["product_name"].fillna(products["product_id"].astype(str)).astype(str)
pid_series = products["product_id"].astype(str)
name_to_pid = dict(zip(product_titles, pid_series))

st.sidebar.header("Settings")
top_n = st.sidebar.slider("Number of recommendations", 5, 30, 10, 1)

# Product select
default_label = product_titles.iloc[0] if len(product_titles)>0 else ""
label = st.selectbox("Choose a product", options=product_titles.tolist(), index=0 if default_label else None)

# Optional user selection
user_ids = meta["user_ids"]
user_default = user_ids[0] if user_ids else ""
user_id = st.selectbox("Choose a user (for collaborative & hybrid)", options=user_ids, index=0 if user_default else None)

def recommend_content(product_label, n=10):
    pid = name_to_pid.get(product_label, None)
    if pid is None:
        st.warning("Product not found in index.")
        return pd.DataFrame()
    row = products.index[products["product_id"].astype(str)==str(pid)][0]
    X_all = tfidf.transform(products["content"].fillna(""))
    dists, nbrs = nn.kneighbors(X_all[row], n_neighbors=n+1)
    idxs = nbrs.ravel()[1:n+1]
    cols = [c for c in ["product_id","product_name","brand","category","colour","size"] if c in products.columns]
    return products.iloc[idxs][cols].reset_index(drop=True)

def recommend_cf(user_id, n=10):
    # Predict scores for all items using precomputed factors
    try:
        uidx = meta["user_ids"].index(str(user_id))
    except ValueError:
        st.warning("User not found in factors.")
        return pd.DataFrame()
    scores = user_factors[uidx].dot(item_factors.T)
    # Top-N indices
    top_idx = np.argsort(-scores)[:n]
    cols = [c for c in ["product_id","product_name","brand","category","colour","size"] if c in products.columns]
    return products.iloc[top_idx][cols].reset_index(drop=True)

def recommend_hybrid(user_id, product_label, n=10):
    c = recommend_content(product_label, n)
    f = recommend_cf(user_id, n)
    if c.empty and f.empty:
        return c
    # Union by product_id preserving order: content first then CF
    seen = set()
    rows = []
    for df_ in [c, f]:
        for _, r in df_.iterrows():
            pid = str(r.get("product_id", ""))
            if pid not in seen:
                rows.append(r)
                seen.add(pid)
            if len(rows) >= n:
                break
        if len(rows) >= n:
            break
    return pd.DataFrame(rows)[:n]

col1, col2, col3 = st.columns(3)
with col1:
    if st.button("🔎 Content-Based"):
        out = recommend_content(label, top_n)
        st.subheader("Content-Based Recommendations")
        st.dataframe(out, use_container_width=True)
with col2:
    if st.button("👥 Collaborative"):
        out = recommend_cf(user_id, top_n)
        st.subheader("Collaborative Filtering Recommendations")
        st.dataframe(out, use_container_width=True)
with col3:
    if st.button("🧪 Hybrid (Union)"):
        out = recommend_hybrid(user_id, label, top_n)
        st.subheader("Hybrid Recommendations")
        st.dataframe(out, use_container_width=True)

st.caption("Content-based uses TF‑IDF over product attributes + cosine neighbors. Collaborative uses a low‑rank SVD on the user‑item matrix. Hybrid returns the union of both.")
