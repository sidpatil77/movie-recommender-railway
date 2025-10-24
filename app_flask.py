from flask import Flask, render_template, request
from recommender.model import MovieRecommender

app = Flask(__name__)
recommender = MovieRecommender("data/movies.csv", "data/credits.csv")

@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = []
    error = None
    if request.method == "POST":
        movie_name = request.form.get("movie")
        if movie_name:
            try:
                recommendations = recommender.recommend(movie_name)
            except ValueError as e:
                error = str(e)
        else:
            error = "Please enter a movie name."
    return render_template("index.html", recommendations=recommendations, error=error)

if __name__ == "__main__":
    app.run(debug=True)
