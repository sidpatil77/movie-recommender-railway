# web_app.py
import streamlit as st
from recommender.model import MovieRecommender

st.set_page_config(page_title="🎬 Movie Recommender", layout="centered")

@st.cache_resource
def load_model():
    return MovieRecommender("data/movies.csv", "data/credits.csv")

recommender = load_model()

st.title("🎬 Movie Recommender System")
st.write("Find movies similar to your favorite film using content-based filtering!")

movie_input = st.text_input("Enter a movie name:", placeholder="e.g. Inception")

if st.button("Recommend"):
    if movie_input:
        try:
            recommendations = recommender.recommend(movie_input)
            st.success("Top 5 Recommendations:")
            for i, movie in enumerate(recommendations, start=1):
                st.markdown(f"**{i}. {movie}**")
        except ValueError as e:
            st.error(str(e))
    else:
        st.warning("Please enter a movie title.")
