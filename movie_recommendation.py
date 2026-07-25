# adult	belongs_to_collection	budget	genres	homepage	id	imdb_id	original_language	original_title	overview	popularity	poster_path	production_companies	production_countries	release_date	revenue	runtime	spoken_languages	status	tagline	title	video	vote_average	vote_count
# FALSE	{'id': 10194, 'name': 'Toy Story Collection', 'poster_path': '/7G9915LfUQ2lVfwMEEhDsn3kT4B.jpg', 'backdrop_path': '/9FBwqcd9IRruEDUrTdcaafOMKUq.jpg'}	30000000	[{'id': 16, 'name': 'Animation'}, {'id': 35, 'name': 'Comedy'}, {'id': 10751, 'name': 'Family'}]	http://toystory.disney.com/toy-story	862	tt0114709	en	Toy Story	Led by Woody, Andy's toys live happily in his room until Andy's birthday brings Buzz Lightyear onto the scene. Afraid of losing his place in Andy's heart, Woody plots against Buzz. But when circumstances separate Buzz and Woody from their owner, the duo eventually learns to put aside their differences.	21.946943	/rhIRbceoE9lR4veEXuwCC2wARtG.jpg	[{'name': 'Pixar Animation Studios', 'id': 3}]	[{'iso_3166_1': 'US', 'name': 'United States of America'}]	30/10/1995	373554033	81	[{'iso_639_1': 'en', 'name': 'English'}]	Released		Toy Story	FALSE	7.7	5415

# Column	Meaning	Useful?
# title	Movie title	✅
# genres	Animation, Comedy, Family	✅ Very useful
# overview	Movie description/story	✅ Very useful
# belongs_to_collection	Movie series, e.g. Toy Story Collection	✅ Useful

# original_language	Original language	✅ Optional
# production_companies	Pixar, Disney, etc.	✅ Optional
# tagline	Short movie slogan	✅ Optional

# popularity	Popularity score	✅ For ranking
# vote_average	Average rating	✅ For ranking
# vote_count	Number of votes	✅ For ranking

# budget, revenue	Financial information	❌ Usually not needed
# poster_path	Poster location	✅ Later for UI
# homepage, imdb_id	External links/IDs	❌ Not for ML



import kagglehub
import pandas as pd
import ast
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st
import os

@st.cache_resource
def load_model():
    model = SentenceTransformer('all-MiniLM-L6-v2')
    return model

@st.cache_data
def load_data():
    def _read(path):
        return pd.read_csv(
            path,
            encoding="utf-8",
            encoding_errors="ignore",  # swap undecodable bytes instead of crashing
            low_memory=False
        )

    try:
        return _read("movies_metadata.csv")
    except FileNotFoundError:
        path = kagglehub.dataset_download("rounakbanik/the-movies-dataset")
        return _read(os.path.join(path, "movies_metadata.csv"))


@st.cache_data
def embedding(combined_text,_model):
    embeddings = _model.encode(combined_text.tolist(), show_progress_bar=True)
    # print(embeddings.shape)
    return embeddings


def extract_genres(genres_str):
    try:
        geners = ast.literal_eval(genres_str)
        return " ".join([genre['name'] for genre in geners])
    except:
        return ""



def recommend_movies(title, pandas_df,embeddings,top_n=10):

    matches = pandas_df[
        pandas_df["original_title"].str.lower() == title.lower()
    ]

    if matches.empty:
        return []

    movie_index = matches.index[0]

    selected_movie_embedding = embeddings[movie_index].reshape(1, -1)
    

    # Compute cosine similarity between the embeddings
    scores = cosine_similarity(selected_movie_embedding, embeddings)[0]
    indexed_scores = list(enumerate(scores))
    indexed_scores = sorted(indexed_scores, key=lambda x: x[1], reverse=True)
    top_movie = indexed_scores[1:top_n+1]

    results=[]

    for index,score in top_movie:
        results.append({
            "title": pandas_df.iloc[index]["original_title"],
            "similarity": score
        })

    return results

    
if __name__ == "__main__":

    pandas_df = load_data()
    model = load_model()
    pandas_df = pandas_df[["genres", "overview", "belongs_to_collection", "original_language", "production_companies", "original_title", "popularity"]]
    pandas_df = pandas_df.dropna(
        subset=["original_title", "overview"]
    ).reset_index(drop=True)
    optional_columns = [
        "genres",
        "belongs_to_collection",
        "original_language",
        "production_companies"
    ]

    pandas_df[optional_columns] = pandas_df[optional_columns].fillna("")
    pandas_df["genres_text"] = pandas_df["genres"].apply(extract_genres)
    combined_text = pandas_df["genres_text"] + " " + pandas_df["overview"] + " " + pandas_df["belongs_to_collection"].astype(str) + " " + pandas_df["original_language"] + " " + pandas_df["production_companies"] + " " + pandas_df["original_title"]
    embeddings = embedding(combined_text,model)


    st.title("Movie Recommendation System")
    title = st.text_input("Movie title", "Life of Brian")
    st.write("The current movie title is", title)

    result = None
    if st.button("Searching for recommendations"):
        with st.spinner(f"Searching for recommendations for {title}..."):
            results = recommend_movies(title, pandas_df, embeddings, top_n=10)
    if results is not None:
        st.write("Recommended movies:")

    
        if len(results)==0:
            st.warning(f"No movie found matching '{title}'")
        else:
            st.success("Movie found")
            for movie in results:
                st.write(f"- {movie['title']} (Similarity: {movie['similarity']:.2f})")


