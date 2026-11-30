# Book Recommendation Engine

Suggests books similar to one you liked, using K-Nearest Neighbors on the Book-Crossings dataset (about 1.1 million ratings).

The ratings are first filtered down to users and books with enough ratings to mean something, then turned into a book × user matrix. The KNN model (cosine distance) finds the books whose rating patterns are closest to the book you picked.

`get_recommends("Where the Heart Is (Oprah's Book Club (Paperback))")` returns that book with its 5 nearest neighbours and their distances.

## Tech

- Python, pandas, scikit-learn (`NearestNeighbors`), SciPy sparse matrices

## Run

Open `book_recommendation_knn.ipynb` in Google Colab and run all cells.


## Web app

The project also includes a Flask web interface:

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000
