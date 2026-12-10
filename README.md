# Quantified Self – Predicting My Movie Ratings

Stephen Borch, CPSC 222, Fall 2026

### Purpose

I started keeping a movie diary on Letterboxd in high school. After logging 472 viewings of 417 different movies, I wanted to see if I could use my past ratings to answer a question I often ask myself when picking a movie. Which movies that I haven’t logged yet am I most likely to give 4.5 or 5 stars?

I compared how often I gave high ratings to movies from different decades and genres. Then I trained a k-nearest neighbors (kNN) classifier and a decision tree to predict my first recorded rating for each movie using its genres and release year. Both models correctly classified 59 of the 84 movies in my testing set. Always predicting 4 stars or below would have gotten 57 right.

I used kNN to build a watchlist from the MovieLens catalog. For example, a score of 13/15 means I gave 4.5 or 5 stars to 13 of the 15 most similar movies in my diary. When two movies have the same score, the one with the higher average MovieLens rating comes first.

### How to Run the Project

Download the repository and unzip it. Keep the notebook, `utils.py`, and all three input CSV files in the same folder. Open Anaconda Prompt or a terminal in that folder. Use Python 3.12 with JupyterLab, pandas, Matplotlib, SciPy, and scikit-learn. Open [QuantifiedSelf.ipynb](QuantifiedSelf.ipynb). Run all of the cells. The graphs, test results, and recommendations appear in the notebook. The final cell creates or overwrites seven CSV files in the main project folder.

### Project Organization

- [QuantifiedSelf.ipynb](QuantifiedSelf.ipynb) contains my introduction, data preparation, exploratory data analysis, classification results, and conclusion.
- [utils.py](utils.py) contains helper functions for cleaning data, creating graphs, evaluating the classifiers, and recommending movies.

**Input files**

| File | Contents |
| --- | --- |
| `Letterboxd_diary.csv` | My 472 diary entries, including ratings, watch dates, release years, and genres |
| `MovieLens_movies.csv` | 9,742 movies with their MovieLens IDs, titles, and genres |
| `MovieLens_ratings.csv` | 100,836 community ratings grouped by movie ID in the notebook to calculate each movie’s average and rating count |

**Output files**

| File | Contents |
| --- | --- |
| `genre_rates.csv` | High-rating counts and percentages by genre |
| `release_decade_rates.csv` | High-rating counts and percentages by release decade, with movies before 1980 grouped together |
| `exact_release_year_rates.csv` | High-rating counts and percentages by individual release year |
| `model_comparison.csv` | Performance of kNN, the decision tree, and the majority-class baseline |
| `testing_set_scores.csv` | Actual outcomes and model scores for the testing set |
| `ranked_watchlist.csv` | All eligible MovieLens recommendations in ranked order |
| `top_10_with_examples.csv` | The top ten recommendations and similar movies I rated highly |

### Outside Users

To see recommendations for a particular genre, change `preferred_genre` from `"Comedy"` to another genre, such as `"Drama"`, in the last code cell of Section 4 and rerun that cell. The full watchlist still includes all genres.

To try the project with your own diary, make a copy of the project and replace `Letterboxd_diary.csv` with your own file that can be found from the Letterboxd data export. Match the six columns in the sample, sort your entries from earliest to latest, and use dates like `12/3/2023`. Include a numeric star rating and a list of genres like `["Horror", "Mystery"]` for each entry. The model needs at least 15 distinct training movies and both rating classes in the training and testing sets for the full evaluation.