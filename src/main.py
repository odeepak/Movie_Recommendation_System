from data_loader import load_data
from content_based import ContentBasedRecommender
from collaborative import CollaborativeFiltering

# Load data
movies, ratings = load_data()

# Models
content_model = ContentBasedRecommender(movies)
collab_model = CollaborativeFiltering(ratings, movies)

# Test Content-Based
print("\nContent-Based Recommendations:")
print(content_model.recommend("Toy Story (1995)"))

# Test Collaborative Filtering
print("\nCollaborative Filtering Recommendations for user 1:")
print(collab_model.recommend(1))
