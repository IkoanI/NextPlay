from cbf import ContentBasedFiltering
import ast

RELEVANCE_THRESHOLD = 0.6

def main():
    cbf = ContentBasedFiltering()
    
    # Create set containing union of tags and genres for all games
    cbf.df["tgu"] = cbf.df.apply(
        lambda row: get_tag_genre_union_for_game(row),
        axis=1
    )
    
    test_games = ["Counter-Strike 2", "FIFA 22", "Celeste", "Geometry Dash", "Fall Guys"]

    for game in test_games:
        recommended = cbf.recommend(game)
        print(f"Recommended Games for {game}:\n"\
              f"{recommended["name"].iloc[1:]}\n"\
              f"Precision@K: {precisionAtK(recommended)}\n"\
              f"Recall@K: {recallAtK(recommended, cbf)}\n")

def get_tag_genre_union_for_game(row):
    return (
        set(ast.literal_eval(row['genres'])) if isinstance(row['genres'], str) else set()
    ) | (
        set(ast.literal_eval(row['tags'])) if isinstance(row['tags'], str) else set()
    )

def count_relevant(all_tgus, query_tgu):
    # Check number of overalapping genres and tags with input game
    # If atleast 60% overlapping, it is a relevant recommendation
    relevant = 0
    for game_tgu in all_tgus:
        relevant += int(len(game_tgu & query_tgu) / len(query_tgu) > RELEVANCE_THRESHOLD)
        
    return relevant

def precisionAtK(recommended):
    # Get query game's tags (first game in recommendations)
    recommended_tgus = recommended["tgu"]
    query_tgu = recommended_tgus.iloc[0]
    
    # Count relevant items found in our recommendations
    relevant = count_relevant(recommended_tgus, query_tgu)
    
    # Compute ratio of relevant items in our recommendation 
    # to all items in our recommnedations (excluding query itself)
    return (relevant - 1) / (len(recommended_tgus) - 1)

def recallAtK(recommended, cbf):
    # Get access to full dataset from the recommender
    all_tgus = cbf.df["tgu"]
    
    # Get query game's tags (first game in recommendations)
    recommended_tgus = recommended["tgu"]
    query_tgu = recommended_tgus.iloc[0]
    
    # Count relevant items found in our recommendations
    recommended_relevant = count_relevant(recommended_tgus, query_tgu)
    
    # Count total relevant items in entire dataset
    total_relevant = count_relevant(all_tgus, query_tgu)
    
    # Compute ratio of relevant items in our recommendation 
    # to all relevant items in our dataset (excluding query itself)
    return (recommended_relevant - 1) / (total_relevant - 1)

if __name__ == "__main__":
    main()