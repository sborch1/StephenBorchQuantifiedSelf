import json
import pandas as pd
import matplotlib.pyplot as plt
import re
import unicodedata
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

   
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

    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    axis_label = "Films rated 4.5 or 5 stars (%)"

    if horizontal:
        bars = ax.barh(table.index, table["Percent"], color="blue")
        ax.set(xlabel=axis_label, xlim=(0, 100))
    else:
        bars = ax.bar(table.index, table["Percent"], color="cyan")
        ax.set(ylabel=axis_label, xlabel="Release decade", ylim=(0, 100))

    labels = []

    for _, row in table.iterrows():
        labels.append(f'{row["Percent"]:.1f}% ({int(row["High ratings"])}/{int(row["Films"])})')

    ax.bar_label(bars, labels=labels, padding=4, fontsize=9)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)

    return fig


def features(films, genre_names):
    """Represent each shared genre as 0 or 1, and a century of release time as one unit"""

    data = {}

    for genre in genre_names:
        data[genre] = [int(genre in tags) for tags in films["Genres"]]
    data["Release year"] = (films["Year"] - 1900) / 100

    return pd.DataFrame(data, index=films.index)


def title_key(title):
    """Compare titles ignoring accents, punctuation and leading articles"""
    
    title = unicodedata.normalize("NFKD", title.casefold().replace("&", " and "))
    title = "".join(ch for ch in title if not unicodedata.combining(ch))
    title = re.sub(r", (the|a|an)$", "", title.strip())
    title = re.sub(r"^(the|a|an) ", "", title)
    
    return "".join(ch for ch in title if ch.isalnum())


def compare_models(first, genre_names):
    """Fit on earlier films and report classification and top-ten ranking on later ones"""

    cutoff = first.iloc[int(len(first) * 0.8)]["Watched Date"]
    train = first[first["Watched Date"] < cutoff]
    test = first[first["Watched Date"] >= cutoff]
    models = {"Baseline": DummyClassifier(strategy="prior"),
              "kNN": KNeighborsClassifier(n_neighbors=15),
              "Decision tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=12, random_state=222)}

    results = []

    predictions = test[["Name", "Year", "High rating"]].copy()

    for name, model in models.items():
        model.fit(features(train, genre_names), train["High rating"])
        x = features(test, genre_names)
        guess = model.predict(x)
        scores = model.predict_proba(x)[:, 1]
        predictions[name] = scores
        ranked = predictions.sort_values([name, "Name", "Year"], ascending=[False, True, True])
        actual = test["High rating"]
        results.append([name, accuracy_score(actual, guess), balanced_accuracy_score(actual, guess),
                        f1_score(actual, guess, zero_division=0), roc_auc_score(actual, scores),
                        int(ranked.head(10)["High rating"].sum())])

    table = pd.DataFrame(results, columns=["Model", "Accuracy", "Balanced accuracy", "Favorite F1",
                                          "Ranking AUC", "Favorites in top 10"])

    return table, predictions, models["kNN"]


def eligible_movies(catalog, diary):
    """Screen against every diary title and common catalog aliases, across all years"""

    seen = set(diary["Name"].map(title_key))
    
    rows = []
    
    for movie in catalog.itertuples(index=False):
        match = re.search(r"\((\d{4})\)\s*$", movie.title)
    
        if not match or movie.genres == "(no genres listed)":
            continue
    
        title = movie.title[:match.start()].strip()
        primary = title.split(" (")[0]
        aliases = re.findall(r"\(([^()]*)\)", title)
        names = [title, primary]
    
        for alias in aliases:
            names.append(re.sub(r"^a\.k\.a\.\s*", "", alias, flags=re.I))
    
        if any(title_key(name) in seen for name in names):
            continue
    
        genres = movie.genres.split("|")
    
        if "IMAX" in genres:
            genres.remove("IMAX")
    
        genres = ["Family" if genre == "Children" else genre for genre in genres]
    
        if not genres:
            continue
    
        rows.append([movie.movieId, primary, int(match.group(1)), genres, movie.ratings_average, movie.ratings_count])
    
    return pd.DataFrame(rows, columns=["ID", "Name", "Year", "Genres", "Ratings average", "Ratings count"])


def recommend(first, catalog, diary, genre_names, model):
    """Refit the preselected kNN ranker and score eligible catalog titles"""
    
    model.fit(features(first, genre_names), first["High rating"])
    
    candidates = eligible_movies(catalog, diary)
    candidates["Score"] = model.predict_proba(features(candidates, genre_names))[:, 1]
    
    return candidates.sort_values(["Score", "Ratings average", "Ratings count", "ID"],
                                  ascending=[False, False, False, True], na_position="last")


def neighbor_examples(ranked, first, genre_names, model, count=10):
    """List up to three highly rated diary neighbors for each top recommendation"""

    top = ranked.head(count).copy()
    indices = model.kneighbors(features(top, genre_names), return_distance=False)

    examples = []

    for positions in indices:
        neighbors = first.iloc[positions]
        favorites = neighbors[neighbors["High rating"]].head(3)
        examples.append(", ".join(favorites["Name"]))

    top["Favorite neighbors in diary"] = examples

    return top