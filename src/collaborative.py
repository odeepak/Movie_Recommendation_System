import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

class CollaborativeFiltering:
    def __init__(self, ratings: pd.DataFrame, movies: pd.DataFrame):
        """
        Initialize the collaborative filtering model.
        :param ratings: DataFrame with columns ['userId', 'movieId', 'rating']
        :param movies: DataFrame with columns ['movieId', 'title']
        """
        self.ratings = ratings
        self.movies = movies

        # Create user-movie matrix
        self.user_movie_matrix = ratings.pivot_table(
            index="userId",
            columns="movieId",
            values="rating"
        ).fillna(0)

        # Compute user similarity
        self.user_similarity = cosine_similarity(self.user_movie_matrix)
        self.user_similarity_df = pd.DataFrame(
            self.user_similarity,
            index=self.user_movie_matrix.index,
            columns=self.user_movie_matrix.index
        )

    def recommend(self, user_id: int, n: int = 5) -> list:
        """
        Recommend top-N movies for a given user.
        :param user_id: ID of the user
        :param n: number of recommendations
        :return: list of movie titles
        """
        if user_id not in self.user_movie_matrix.index:
            return ["User not found!"]

        # Get similarity scores for the user
        sim_scores = self.user_similarity_df[user_id].copy()
        sim_scores[user_id] = 0  # Ignore self-similarity

        # Compute weighted scores
        weighted_scores = np.dot(sim_scores.values, self.user_movie_matrix.values)
        if sim_scores.sum() != 0:
            weighted_scores = weighted_scores / sim_scores.sum()

        recommendations = pd.Series(weighted_scores, index=self.user_movie_matrix.columns)

        # Remove movies already watched by the user
        watched = [movie for movie in self.ratings[self.ratings["userId"] == user_id]["movieId"]
                   if movie in recommendations.index]
        recommendations = recommendations.drop(labels=watched)

        # Return top-N movie titles
        top_movies = recommendations.sort_values(ascending=False).head(n)
        return self.movies[self.movies["movieId"].isin(top_movies.index)]["title"].tolist()
