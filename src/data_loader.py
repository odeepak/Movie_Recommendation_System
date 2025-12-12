import os
import pandas as pd

def load_data():
    base_path = os.path.dirname(__file__)  # points to src/
    movies = pd.read_csv(os.path.join(base_path, "data/movies.csv"))
    ratings = pd.read_csv(os.path.join(base_path, "data/ratings.csv"))
    return movies, ratings
