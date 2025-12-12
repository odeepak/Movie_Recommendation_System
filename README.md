Movie Recommendation System

A Python-based Movie Recommendation System built with Content-Based Filtering and Collaborative Filtering, featuring a Streamlit web app interface.
movie_recommendation_system/

├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── content_based.py
│   ├── collaborative.py
│   └── main.py
├── data/
│   ├── movies.csv
│   └── ratings.csv
│
├── app/
│   └── streamlit_app.py
│
├── models/
│
├── requirements.txt
└── README.md
Features

Content-Based Recommendation: Recommends movies based on genre similarity.

Collaborative Filtering: Recommends movies based on similar user ratings.

Hybrid System Ready: Can be extended to combine content + collaborative filtering.

Streamlit Interface: User-friendly web interface to select movies and get recommendations.

PyCharm Friendly: Run the project easily in any Python environment.
Datasets

movies.csv — Contains movie IDs, titles, and genres.

ratings.csv — Contains user ratings for movies.

You can replace these datasets with MovieLens 100K or 1M dataset for more accurate recommendations.

Installation

Clone the repository or download the project.

Navigate to the project folder:

cd movie_recommendation_system


Create a virtual environment (recommended):

python -m venv .venv


Activate the virtual environment:

Windows:

.venv\Scripts\activate


Mac/Linux:

source .venv/bin/activate


Install dependencies:

pip install -r requirements.txt

Running the Project
1. Run main models:
python src/main.py


This will show Content-Based and Collaborative Filtering recommendations in the console.

2. Run Streamlit Web App:
streamlit run app/streamlit_app.py
Technologies Used

Python 3.12+

pandas, numpy, scikit-learn

Streamlit (for web interface)

Flask (optional for REST API)

Surprise (optional for advanced collaborative filtering)

🔧 How to Use

Open the Streamlit app.

Select a movie from the dropdown.

Click Recommend.

Get a list of similar movies based on genre similarity.