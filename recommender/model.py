import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ast

class MovieRecommender:
    def __init__(self, movies_path, credits_path):
        self.movies = pd.read_csv(movies_path)
        self.credits = pd.read_csv(credits_path)
        self._prepare()

    def _prepare(self):
        # Merge datasets on ID
        self.movies = self.movies.merge(self.credits, left_on='id', right_on='movie_id')

        # Rename columns to remove trailing spaces
        self.movies.rename(columns=lambda x: x.strip(), inplace=True)

        # Use 'title' or fallback to 'original_title'
        if 'title' not in self.movies.columns and 'original_title' in self.movies.columns:
            self.movies['title'] = self.movies['original_title']

        # Select necessary columns
        self.movies = self.movies[['id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]

        # Handle missing overviews
        self.movies['overview'] = self.movies['overview'].fillna("")

        # Convert stringified lists to actual lists
        for col in ['genres', 'keywords', 'cast', 'crew']:
            self.movies[col] = self.movies[col].apply(self._parse)

        # Create tags for each movie
        self.movies['tags'] = self.movies.apply(self._create_tags, axis=1)

        # Join tags into a string
        self.movies['tags'] = self.movies['tags'].apply(lambda x: " ".join(x))

        # Vectorize text
        self.cv = CountVectorizer(max_features=5000, stop_words='english')
        self.vectors = self.cv.fit_transform(self.movies['tags'])

        # Compute similarity
        self.similarity = cosine_similarity(self.vectors)

    def _parse(self, text):
        try:
            return [i['name'] for i in ast.literal_eval(text)]
        except:
            return []

    def _create_tags(self, row):
        # Safely handle missing overviews
        overview_words = row['overview'].split() if isinstance(row['overview'], str) else []

        # Extract director
        director = ''
        for member in row['crew']:
            if isinstance(member, dict) and member.get('job') == 'Director':
                director = member['name']
                break

        return (
            overview_words +
            row['genres'] +
            row['keywords'] +
            row['cast'][:5] +
            [director]
        )

    def recommend(self, movie_title):
        movie_title = movie_title.lower()
        self.movies['title_lower'] = self.movies['title'].str.lower()

        if movie_title not in self.movies['title_lower'].values:
            raise ValueError(f"Movie '{movie_title}' not found in the dataset.")

        index = self.movies[self.movies['title_lower'] == movie_title].index[0]
        distances = list(enumerate(self.similarity[index]))
        distances = sorted(distances, key=lambda x: x[1], reverse=True)[1:6]

        return [self.movies.iloc[i[0]]['title'] for i in distances]
