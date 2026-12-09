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
    """Count films and calculate the percentage rated at least 4.5 stars"""
    table = movies.groupby(column)["High rating"].agg(["count", "sum"])
    table.columns = ["Films", "High ratings"]
    table["Percent"] = 100 * table["High ratings"] / table["Films"]
    return table

def plot_rating_bars(table, title, horizontal=False):
    """Label each group with its favorite percentage and favorite/total films"""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    axis_label = "Films rated 4.5 or 5 stars (%)"
    if horizontal:
        bars = ax.barh(table.index, table["Percent"], color="#297565")
        ax.set(xlabel=axis_label, xlim=(0, 100))
    else:
        bars = ax.bar(table.index, table["Percent"], color="#446986")
        ax.set(ylabel=axis_label, xlabel="Release decade", ylim=(0, 100))
    labels = []
    for _, row in table.iterrows():
        labels.append(f'{row["Percent"]:.1f}% ({int(row["High ratings"])}/{int(row["Films"])})')
    ax.bar_label(bars, labels=labels, padding=4, fontsize=9)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    return fig