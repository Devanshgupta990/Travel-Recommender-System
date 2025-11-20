import streamlit as st
import pandas as pd
import os
import joblib
import base64
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# 🔥 BACKGROUND + UI CSS
# -----------------------------
def add_bg(image_file):
    if os.path.exists(image_file):
        with open(image_file, "rb") as f:
            data = f.read()
        encoded = base64.b64encode(data).decode()

        css = f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
            font-family: 'Segoe UI', sans-serif;
        }}

        .glass {{
            background: rgba(255, 255, 255, 0.12);
            padding: 25px;
            border-radius: 16px;
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.25);
            box-shadow: 0 4px 30px rgba(0,0,0,0.25);
        }}

        .center-btn {{
            display: flex;
            justify-content: center;
            align-items: center;
            margin-top: 18px;
            margin-bottom: 10px;
        }}

        .title-style {{
            font-size: 48px !important;
            font-weight: 800 !important;
            color: #ffffff;
            text-shadow: 1px 1px 5px black;
        }}

        .examples-title {{
            font-size: 22px !important;
            font-weight: 700 !important;
            color: #ffffff;
            margin-top: 18px;
        }}

        .example-item {{
            font-size: 19px !important;
            font-weight: 600 !important;
            color: #f3f3f3;
            padding-left: 10px;
        }}
        </style>
        """
        st.markdown(css, unsafe_allow_html=True)


add_bg("imageee.png")

# -----------------------------
# CONFIG
# -----------------------------
DATA_PATH = "Expanded_Indian_Travel_Dataset_Updated.csv"
MODEL_PATH = "tfidf_model.joblib"

# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_data
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df.fillna("", inplace=True)

    df["combined_text"] = (
        df["Destination Name"].astype(str) + " " +
        df["State"].astype(str) + " " +
        df["Region"].astype(str) + " " +
        df["Category"].astype(str) + " " +
        df["Popular Attraction"].astype(str) + " " +
        df["Accessibility"].astype(str) + " " +
        df["Nearest Airport"].astype(str) + " " +
        df["Nearest Railway Station"].astype(str)
    )
    return df

df = load_data()

# -----------------------------
# TF-IDF MODEL
# -----------------------------
def build_or_load_tfidf(df, model_path=MODEL_PATH):
    if os.path.exists(model_path):
        return joblib.load(model_path)

    vec = TfidfVectorizer(stop_words="english")
    X = vec.fit_transform(df["combined_text"].values.astype(str))

    joblib.dump((vec, X), model_path)
    return vec, X

vectorizer, X_matrix = build_or_load_tfidf(df)

# -----------------------------
# MMR-BASED DIVERSE RECOMMENDER
# -----------------------------
def get_top_k_recs(query, k=5, lambda_param=0.75):
    if not query.strip():
        return pd.DataFrame()

    q_vec = vectorizer.transform([query])
    sims = cosine_similarity(q_vec, X_matrix)[0]

    df_scores = df.copy()
    df_scores["score"] = sims

    indices = list(df_scores.sort_values("score", ascending=False).index)

    if len(indices) == 0:
        return pd.DataFrame()

    selected = [indices[0]]  # best match
    dense_matrix = X_matrix.toarray()

    for _ in range(1, k):
        remaining = list(set(indices) - set(selected))
        mmr_scores = []

        for idx in remaining:
            relevance = sims[idx]

            diversity = max([
                cosine_similarity(
                    dense_matrix[idx].reshape(1, -1),
                    dense_matrix[s].reshape(1, -1)
                )[0][0] for s in selected
            ])

            mmr = lambda_param * relevance - (1 - lambda_param) * diversity
            mmr_scores.append((idx, mmr))

        next_idx = sorted(mmr_scores, key=lambda x: x[1], reverse=True)[0][0]
        selected.append(next_idx)

        if len(selected) >= k:
            break

    return df.loc[selected].reset_index(drop=True)

# -----------------------------
# SESSION STATES
# -----------------------------
if "page" not in st.session_state:
    st.session_state.page = "home"
if "last_query" not in st.session_state:
    st.session_state.last_query = ""
if "results" not in st.session_state:
    st.session_state.results = None
if "selected_place" not in st.session_state:
    st.session_state.selected_place = None

# -----------------------------
# HOME PAGE
# -----------------------------
def show_home():
    st.markdown("<h1 class='title-style'>🧭 Travel Place Recommender</h1>", unsafe_allow_html=True)

    st.markdown("<div class='glass'>", unsafe_allow_html=True)

    query = st.text_area("✍️ Describe your ideal place:", height=140, key="input_desc")

    st.markdown("<div class='center-btn'>", unsafe_allow_html=True)
    if st.button("🔍 Get Recommendations"):
        if query.strip() == "":
            st.warning("Please enter a description first!")
        else:
            st.session_state.last_query = query
            st.session_state.results = get_top_k_recs(query, k=5)
            st.session_state.page = "results"
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<p class='examples-title'>Examples:</p>", unsafe_allow_html=True)
    st.markdown("<p class='example-item'>• beach, nightlife, budget</p>", unsafe_allow_html=True)
    st.markdown("<p class='example-item'>• historical temples, architecture</p>", unsafe_allow_html=True)
    st.markdown("<p class='example-item'>• hill station, waterfalls, cold weather</p>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------
# RESULTS PAGE
# -----------------------------
def show_results():
    st.markdown("<h2 style='color:white;'>Top 5 Recommendations</h2>", unsafe_allow_html=True)
    st.markdown(f"**Query:** {st.session_state.last_query}")

    results = st.session_state.results

    if results is None or results.empty:
        st.info("No results found.")
        if st.button("⬅ Back"):
            st.session_state.page = "home"
        return

    for idx, row in results.iterrows():
        st.markdown("<div class='glass'>", unsafe_allow_html=True)

        cols = st.columns([1.2, 3, 1])

        with cols[0]:
            if row["Image_Link"]:
                st.image(row["Image_Link"], use_container_width=True)
            else:
                st.write("No Image")

        with cols[1]:
            st.subheader(row["Destination Name"])
            st.write(f"**Category:** {row['Category']}")
            st.write(f"**State:** {row['State']} | **Region:** {row['Region']}")
            st.write(row["Popular Attraction"][:220] + "...")

        with cols[2]:
            if st.button("View Details", key=f"view_{idx}"):
                st.session_state.selected_place = row["Destination Name"]
                st.session_state.page = "detail"

        st.markdown("</div><br>", unsafe_allow_html=True)

    if st.button("⬅ Back"):
        st.session_state.page = "home"

# -----------------------------
# DETAIL PAGE
# -----------------------------
def show_detail():
    name = st.session_state.selected_place

    row_df = df[df["Destination Name"].str.lower() == name.lower()]
    if row_df.empty:
        st.error("Place not found.")
        return

    row = row_df.iloc[0]

    st.markdown(f"<h2 style='color:white;'>{name}</h2>", unsafe_allow_html=True)
    st.markdown("<div class='glass'>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.4, 2])

    with c1:
        st.image(row["Image_Link"], use_container_width=True)

    with c2:
        st.subheader("About")
        st.write(row["Popular Attraction"])

        st.subheader("Accessibility")
        st.write(row["Accessibility"])

        st.subheader("Nearest Airport")
        st.write(row["Nearest Airport"])

        st.subheader("Nearest Railway Station")
        st.write(row["Nearest Railway Station"])

        if row["Maps_Link"]:
            st.markdown(f"[📍 Open in Google Maps]({row['Maps_Link']})")

    st.markdown("</div>", unsafe_allow_html=True)

    if st.button("⬅ Back to Results"):
        st.session_state.page = "results"

    if st.button("🔄 New Search"):
        st.session_state.page = "home"

# -----------------------------
# ROUTER
# -----------------------------
if st.session_state.page == "home":
    show_home()
elif st.session_state.page == "results":
    show_results()
elif st.session_state.page == "detail":
    show_detail()
