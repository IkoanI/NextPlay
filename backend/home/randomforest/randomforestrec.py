import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import RandomForestClassifier

class RandomForest:
    def __init__(self):
        self.df_main = pd.read_csv("home/dataset/cleaned_games.csv")
        df_encoded = pd.read_csv("home/dataset/games_hot_encoded.csv")

        min_len = min(len(self.df_main), len(df_encoded))
        self.df_main = self.df_main.iloc[:min_len].reset_index(drop=True)
        df_encoded = df_encoded.iloc[:min_len].reset_index(drop=True)

        mask = self.df_main["num_reviews_total"] > 0
        self.df_main = self.df_main[mask].reset_index(drop=True)
        df_encoded = df_encoded[mask].reset_index(drop=True)

        self.df_main["positive_ratio"] = self.df_main["positive"] / self.df_main["num_reviews_total"]
        self.df_main["target_highly_rated"] = (self.df_main["positive_ratio"] >= 0.7).astype(int)

        numeric_cols = [
            "peak_ccu",
            "price",
            "positive",
            "num_reviews_total",
            "recommendations",
            "average_playtime_forever",
            "average_playtime_2weeks",
        ]

        X_num = self.df_main[numeric_cols].fillna(0)
        X_cat = df_encoded.fillna(0)
        X = pd.concat([X_num, X_cat], axis=1)

        scaler = StandardScaler()
        X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

        y = self.df_main["target_highly_rated"].values

        rf_clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )

        rf_clf.fit(X, y)

        self.df_main["predicted_score"] = rf_clf.predict_proba(X)[:, 1]

        self.content_features = df_encoded.values

    def recommend(self, game_name, top_n=10, min_quality=0.7):
        if game_name not in self.df_main["name"].values:
            print(f"Game '{game_name}' not found in dataset.")
            return

        idx = self.df_main.index[self.df_main["name"] == game_name][0]

        query_vec = self.content_features[idx].reshape(1, -1)
        sim_scores = cosine_similarity(query_vec, self.content_features)[0]

        recs = pd.DataFrame(
            {
                "name": self.df_main["name"],
                "similarity": sim_scores,
                "predicted_score": self.df_main["predicted_score"],
            }
        )

        recs = recs[recs["name"] != game_name]

        recs["combined_score"] = (
            0.7 * recs["similarity"] + 0.3 * recs["predicted_score"]
        )

        recs = recs[recs["predicted_score"] >= min_quality]

        top_recs = recs.sort_values("combined_score", ascending=False).head(top_n)

        # print(f"\nRecommended games similar to '{game_name}':\n")
        # for _, row in top_recs.iterrows():
        #     print(
        #         f"  {row['name']:<40}  "
        #         f"(Sim: {row['similarity']:.3f}, Pred: {row['predicted_score']:.2f})"
        #     )
        
        return top_recs
