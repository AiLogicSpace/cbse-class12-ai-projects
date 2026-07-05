"""
app.py
------
Streamlit live-demo dashboard for the Content-Based Movie Recommendation
System.

Run:
    streamlit run app.py
"""

import streamlit as st

from recommender import MovieRecommender

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬")

st.title("🎬 Movie Recommendation System")
st.caption("CBSE Class 12 AI (843) — Recommendation System Project | AI Project Cycle Demo")
st.caption("Technique: Content-Based Filtering using TF-IDF + Cosine Similarity")

engine = MovieRecommender()

st.subheader("🎯 Pick a Movie You Like")
selected_movie = st.selectbox("Choose a movie:", engine.get_titles())
top_n = st.slider("Number of recommendations", 3, 10, 5)

if st.button("🍿 Get Recommendations", type="primary"):
    recs = engine.recommend(selected_movie, top_n=top_n)
    if recs is None:
        st.error("Movie not found in database.")
    else:
        st.success(f"Because you liked **{selected_movie}**, you might enjoy:")
        for i, r in enumerate(recs, 1):
            st.write(f"**{i}. {r['title']}** — *{r['genres']}*  (similarity score: {r['similarity']})")

st.divider()
st.subheader("📊 About the Movie Database")
st.write(f"Total movies in database: {len(engine.df)}")
st.dataframe(engine.df[["title", "genres"]])

st.caption(
    "How it works: each movie's genres + description are converted into a "
    "TF-IDF vector (a numerical representation of important words). Cosine "
    "similarity then measures how 'close' two movies are in this vector "
    "space — movies with similar themes/genres end up with higher similarity scores."
)
