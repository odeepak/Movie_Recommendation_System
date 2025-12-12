import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ContentBasedRecommender:
    def __init__(self, movies):
        self.movies = movies
        self.movies["genres"] = self.movies["genres"].fillna("")
        self.tfidf = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.tfidf.fit_transform(self.movies["genres"])
        self.cosine_sim = cosine_similarity(self.tfidf_matrix)

    def recommend(self, title, n=5):
        if title not in self.movies["title"].values:
            return ["Movie not found!"]

        idx = self.movies.index[self.movies["title"] == title][0]
        scores = list(enumerate(self.cosine_sim[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:n+1]

        recommended = self.movies.iloc[[i[0] for i in scores]]["title"].tolist()
        return recommended
