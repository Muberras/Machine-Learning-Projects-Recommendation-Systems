import streamlit as st
import pandas as pd
import joblib
from difflib import get_close_matches
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer

st.set_page_config(page_title="🍽️ Restaurant Recommender", page_icon="🍽️", layout="wide")
st.title("🍽️ Restaurant Recommendation System (Content-Based)")

@st.cache_resource
def load_assets():
    data = pd.read_csv("restaurants_index.csv")
    tfidf = joblib.load("tfidf_rest.pkl")
    nn = joblib.load("nn_rest.joblib")
    return data, tfidf, nn

data, tfidf, nn = load_assets()

st.markdown("""This app recommends **similar restaurants** based on **Type** (e.g., cuisines),
enriched with **City** and **Price Range**. It uses TF‑IDF + cosine nearest neighbors.""")

st.sidebar.header("Settings")
k = st.sidebar.slider("Number of recommendations", 5, 30, 10, 1)

names = data["Name"].astype(str).fillna("").tolist()
default_name = names[0] if names else ""
name = st.selectbox("Choose a restaurant", options=names, index=names.index(default_name) if default_name in names else 0)

def resolve_name(n):
    if n in names:
        return n
    match = get_close_matches(n, names, n=1, cutoff=0.6)
    if match:
        return match[0]
    raise ValueError(f"Restaurant '{n}' not found.")

def recommend(n, topk=10):
    n_resolved = resolve_name(n)
    row_idx = data.index[data["Name"] == n_resolved][0]
    X_all = tfidf.transform(data["content"].fillna(""))
    distances, nbrs = nn.kneighbors(X_all[row_idx], n_neighbors=topk+1)
    idxs = nbrs.ravel()[1:topk+1]  # skip self
    cols = [c for c in ["Name","Type","Location","Price_Range"] if c in data.columns]
    return data.iloc[idxs][cols].reset_index(drop=True)

if st.button("🔍 Get Recommendations"):
    try:
        out = recommend(name, topk=k)
        st.subheader("Recommended Restaurants")
        st.dataframe(out, use_container_width=True)
    except Exception as e:
        st.error(str(e))

st.caption("Powered by TF‑IDF over 'Type' (+ City & Price Range) and cosine NearestNeighbors.")
