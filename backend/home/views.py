from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.http import require_http_methods
from .cbf.cbf import ContentBasedFiltering
from .logreg.logregrec import LogisticRegression
from .randomforest.randomforestrec import RandomForest
import json

# Initialize the CBF model once
cbf_model = ContentBasedFiltering()
lr_model = LogisticRegression()
rf_model = RandomForest()

@require_http_methods(["GET"])
def get_recommended_games(request):
    """
    GET endpoint to get recommended games based on a game name.
    Query parameters:
        - game_name: The name of the game to get recommendations for
        - n: Number of recommendations to return (default: 10)
    """
    try:
        game_name = request.GET.get('game_name')
        n = request.GET.get('n', 10)
        model = request.GET.get('model')
        
        if not game_name:
            return JsonResponse(
                {'error': 'game_name query parameter is required'},
                status=400
            )
        
        # Convert n to integer
        try:
            n = int(n)
        except ValueError:
            return JsonResponse(
                {'error': 'n parameter must be an integer'},
                status=400
            )
        
        if model == "lr":
            recommendations = lr_model.recommend(game_name, top_n=n)
        
        elif model == "rf":
            recommendations = rf_model.recommend(game_name, top_n=n)
            
        else:
            recommendations = cbf_model.recommend(game_name, n=n).iloc[1:]
        
        result = recommendations.to_dict('records')
        
        return JsonResponse({
            'recommendations': result
        }, status=200)
        
    except KeyError:
        return JsonResponse(
            {'error': f'Game "{game_name}" not found in dataset'},
            status=404
        )
    except Exception as e:
        return JsonResponse(
            {'error': str(e)},
            status=500
        )
        
@require_http_methods(["GET"])
def get_titles(request):
    titles = cbf_model.df["name"].tolist()
    return JsonResponse({
        'titles': titles
    }, status=200)
        
