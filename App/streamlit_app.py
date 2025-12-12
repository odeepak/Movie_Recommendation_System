import streamlit as st
import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# Load Data
# -------------------------------
@st.cache_data
def load_movies():
    # Get the absolute path of the current script
    base_path = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_path, "../src/data/movies.csv")  # Go up one folder, then into src/data
    movies = pd.read_csv(file_path)
    movies["genres"] = movies["genres"].fillna("unknown")  # Fill missing genres
    return movies

movies = load_movies()

# -------------------------------
# Build TF-IDF model
# -------------------------------
@st.cache_resource
def build_model():
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(movies["genres"])
    cosine_sim = cosine_similarity(tfidf_matrix)
    return cosine_sim

cosine_sim = build_model()

# -------------------------------
# Recommendation Function
# -------------------------------
def get_recommendations(title, n=5):
    if title not in movies["title"].values:
        return ["Movie not found!"]

    idx = movies.index[movies["title"] == title][0]
    scores = list(enumerate(cosine_sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:n+1]

    recommended = movies.iloc[[i[0] for i in scores]]["title"].tolist()
    return recommended

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🎬 Movie Recommendation System")
st.write("Get similar movie recommendations based on genres!")

st.subheader("Select a Movie")
selected_movie = st.selectbox("Choose a movie:", movies["title"].values)

if st.button("Recommend"):
    st.subheader("Recommended Movies:")
    recommendations = get_recommendations(selected_movie)
    for movie in recommendations:
        st.write("➡️", movie)

st.write("---")
st.write("Developed in **Streamlit + PyCharm** 🚀")
