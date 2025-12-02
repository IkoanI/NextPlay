from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
from sklearn.neighbors import NearestNeighbors

class ContentBasedFiltering:
    def __init__(self):
        self.df = pd.read_csv("home/dataset/cleaned_games.csv")

        # Build TF-IDF matrix
        tfidf = TfidfVectorizer(
            max_features=5000,      # limits vocabulary size
            min_df=2,               # ignore very rare words
            max_df=0.8,             # ignore extremely common words
        )
        self.tfidf_matrix = tfidf.fit_transform(self.df["text"])

        # Get index location of every game
        self.indices = pd.Series(self.df.index, index=self.df["name"]).drop_duplicates()
    
    def recommend(self, game_name, n=10):
        idx = self.indices[game_name]
        # Use K-Nearest Neighbours to cluster similar games based on their text features
        nn = NearestNeighbors(metric='cosine', algorithm='brute')
        nn.fit(self.tfidf_matrix)
        
        # First result will always be the same game so we get the best n+1 and ignore the first
        _, indices = nn.kneighbors(self.tfidf_matrix[idx].reshape(1, -1), n_neighbors=n+1)
        return self.df.iloc[indices[0]]