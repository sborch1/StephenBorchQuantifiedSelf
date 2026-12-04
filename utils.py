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

def rate_table(movies, column):
    """Count films and calculate the percentage rated at least 4.5 stars."""
    table = movies.groupby(column)["High rating"].agg(["count", "sum"])
    table.columns = ["Films", "High ratings"]
    table["Percent"] = 100 * table["High ratings"] / table["Films"]
    return table