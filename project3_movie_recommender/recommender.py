"""
recommender.py
----------------
Core content-based movie recommendation engine for the CBSE Class 12 AI
"Movie Recommendation System" project.

Uses TF-IDF vectorization + cosine similarity over each movie's combined
genre + description text -- a standard, easily-explainable content-based
recommendation technique for a CBSE AI viva.

Run directly for a command-line demo:
    python recommender.py
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = "data/movies.csv"


class MovieRecommender:
    def __init__(self, data_path: str = DATA_PATH):
        self.df = pd.read_csv(data_path)
        self.df["combined_features"] = self.df["genres"] + " " + self.df["description"]

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["combined_features"])
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)

        self.title_to_index = {
            title.lower(): idx for idx, title in enumerate(self.df["title"])
        }

    def get_titles(self):
        return list(self.df["title"])

    def recommend(self, movie_title: str, top_n: int = 5):
        key = movie_title.lower().strip()
        if key not in self.title_to_index:
            return None  # movie not found

        idx = self.title_to_index[key]
        scores = list(enumerate(self.similarity_matrix[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        scores = [s for s in scores if s[0] != idx][:top_n]

        results = []
        for movie_idx, score in scores:
            row = self.df.iloc[movie_idx]
            results.append({
                "title": row["title"],
                "genres": row["genres"],
                "similarity": round(float(score), 3),
            })
        return results


def main():
    engine = MovieRecommender()
    print(f"Loaded {len(engine.df)} movies.\n")

    demo_movie = "Dangal"
    print(f"Top 5 recommendations if you liked '{demo_movie}':\n")
    recs = engine.recommend(demo_movie, top_n=5)
    for r in recs:
        print(f"  {r['title']:35s} (genres: {r['genres']:25s} similarity: {r['similarity']})")


if __name__ == "__main__":
    main()
