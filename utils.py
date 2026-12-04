import json
import pandas as pd

def clean_diary(diary):
    """Cleans diary data and order viewings by watched date"""
    movies = diary.copy()
    movies["Name"] = movies["Name"].str.strip()
    movies["Watched Date"] = pd.to_datetime(movies["Watched Date"], format="%m/%d/%Y")
    movies["Genres"] = movies["Genres"].apply(json.loads)
    movies["Watch Year"] = movies["Watched Date"].dt.year
    return movies.sort_values(["Watched Date", "Movie ID"])