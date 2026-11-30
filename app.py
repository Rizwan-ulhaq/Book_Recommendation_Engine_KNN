# Flask web page for the book recommendation engine.
# Type a book title and get the 5 books nearest to it (KNN, cosine
# distance) from the Book-Crossings dataset - same model as the notebook.

import os
import zipfile
import urllib.request

import pandas as pd
from flask import Flask, render_template, request, jsonify
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

app = Flask(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "book_data")
ZIP_URL = "https://cdn.freecodecamp.org/project-data/books/book-crossings.zip"

_model = None
_titles = None


def load_model():
    """Download the data (first run only) and fit the KNN model."""
    global _model, _titles
    if _model is not None:
        return
    if not os.path.exists(os.path.join(DATA_DIR, "BX-Book-Ratings.csv")):
        os.makedirs(DATA_DIR, exist_ok=True)
        zip_path = os.path.join(DATA_DIR, "book-crossings.zip")
        req = urllib.request.Request(ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r, open(zip_path, "wb") as f:
            f.write(r.read())
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATA_DIR)

    books = pd.read_csv(os.path.join(DATA_DIR, "BX-Books.csv"),
                        sep=";", encoding="latin-1", on_bad_lines="skip",
                        usecols=["ISBN", "Book-Title"], dtype=str)
    ratings = pd.read_csv(os.path.join(DATA_DIR, "BX-Book-Ratings.csv"),
                          sep=";", encoding="latin-1", on_bad_lines="skip")

    user_counts = ratings["User-ID"].value_counts()
    book_counts = ratings["ISBN"].value_counts()
    ratings = ratings[ratings["User-ID"].isin(user_counts[user_counts > 200].index)]
    ratings = ratings[ratings["ISBN"].isin(book_counts[book_counts > 100].index)]

    df = ratings.merge(books, on="ISBN").drop_duplicates(["User-ID", "Book-Title"])
    matrix = df.pivot(index="Book-Title", columns="User-ID",
                      values="Book-Rating").fillna(0)

    _titles = list(matrix.index)
    _model = NearestNeighbors(metric="cosine", algorithm="brute")
    _model.fit(csr_matrix(matrix.values))


def find_title(query):
    query = query.strip().lower()
    for title in _titles:
        if title.lower() == query:
            return title
    for title in _titles:
        if query in title.lower():
            return title
    return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/recommend")
def recommend():
    load_model()
    title = find_title(request.args.get("title", ""))
    if title is None:
        return jsonify(error="Book not found. Try another title."), 404
    distances, indices = _model.kneighbors(
        _model._fit_X[_titles.index(title)].reshape(1, -1), n_neighbors=6)
    neighbours = [{"title": _titles[i], "distance": round(float(d), 3)}
                  for d, i in zip(distances[0], indices[0]) if _titles[i] != title]
    return jsonify(book=title, recommendations=neighbours[:5])


if __name__ == "__main__":
    app.run(debug=True)
