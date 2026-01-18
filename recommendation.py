import os
import zipfile
import requests
import io
import argparse
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = "MovieLens-small"

def download_and_extract(url=DATA_URL, target_dir=DATA_DIR):
    if os.path.exists(target_dir):
        print(f"{target_dir} już istnieje — pomijam pobieranie.")
        return
 
    print("Pobieram MovieLens (ml-latest-small)...")
    r = requests.get(url)
    z = zipfile.ZipFile(io.BytesIO(r.content))
 
    # Rozpakuj do katalogu docelowego
    z.extractall()
 
    # MovieLens zawsze tworzy ml-latest-small → zmieniamy nazwę
    extracted_dir = "ml-latest-small"
    if extracted_dir != target_dir:
        os.rename(extracted_dir, target_dir)
 
    print(f"Pobrano i rozpakowano do: {target_dir}")

def load_dfs(data_dir=DATA_DIR):
    movies = pd.read_csv(os.path.join(data_dir, "movies.csv"))
    ratings = pd.read_csv(os.path.join(data_dir, "ratings.csv"))
    tags_path = os.path.join(data_dir, "tags.csv")
    tags = pd.read_csv(tags_path) if os.path.exists(tags_path) else pd.DataFrame(columns=["userId","movieId","tag","timestamp"])
    return movies, ratings, tags

def basic_stats(movies, ratings, tags, top_n=20):
    print("Liczba filmów:", len(movies))
    print("Liczba ocen:", len(ratings))
    print("Liczba tagów:", len(tags))


    popularity = ratings.groupby("movieId").size().reset_index(name="count").sort_values("count", ascending=False)
    pop = popularity.merge(movies, on="movieId")[["movieId", "title", "count"]].head(top_n)
    print("\nTop", top_n, "najpopularniejszych filmów (liczba ocen):")
    print(pop.to_string(index=False))


    users = ratings.groupby("userId").size().reset_index(name="count").sort_values("count", ascending=False)
    print("\nTop", top_n, "użytkowników z największą liczbą ocen (userId, count):")
    print(users.head(top_n).to_string(index=False))


    print("\nRozkład ocen (counts):")
    print(ratings['rating'].value_counts().sort_index())

    plt.figure(figsize=(6,4))
    sns.countplot(x="rating", data=ratings, palette="Blues")
    plt.title("Rozkład ocen")
    plt.show()

def top_n_popular(ratings, movies, n=10):

    popularity = ratings.groupby("movieId").size().reset_index(name="count")
    top = popularity.merge(movies, on="movieId").sort_values("count", ascending=False).head(n)
    return top[["movieId", "title", "count"]]

def top_n_highest_avg(ratings, movies, n=10, min_ratings=5):

    agg = ratings.groupby("movieId").agg({'rating':['mean','count']})
    agg.columns = ['mean_rating','count']
    agg = agg.reset_index()
    agg = agg[agg['count'] >= min_ratings]
    top = agg.merge(movies, on="movieId").sort_values("mean_rating", ascending=False).head(n)
    return top[["movieId","title","mean_rating","count"]]

# Content-based: TF-IDF na genres + agregowane tagi
def build_content_matrix(movies, tags):

    movies = movies.copy()
    movies['genres_proc'] = movies['genres'].fillna('').str.replace('|', ' ')
    if not tags.empty:
        tags_agg = tags.groupby('movieId')['tag'].apply(lambda x: ' '.join(map(str, x))).reset_index()
    else:
        tags_agg = pd.DataFrame(columns=['movieId','tag'])
    movies = movies.merge(tags_agg, how='left', on='movieId')
    movies['tag'] = movies['tag'].fillna('')
    movies['content'] = (movies['genres_proc'] + ' ' + movies['tag'] + ' ' + movies['title']).str.lower()
    tf = TfidfVectorizer(stop_words='english', ngram_range=(1,2))
    tfidf_matrix = tf.fit_transform(movies['content'])
    return movies, tfidf_matrix, tf

def get_similar_movies_by_title(title, movies, tfidf_matrix, topn=10):

    matches = movies[movies['title'].str.lower().str.contains(title.lower(), na=False)]
    if matches.empty:
        print("Nie znaleziono filmu o tytule zawierającym:", title)
        return pd.DataFrame()
    idx = matches.index[0]
    cosine_similarities = linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()
    related_idx = cosine_similarities.argsort()[::-1]

    related_idx = related_idx[related_idx != idx]
    top_idx = related_idx[:topn]
    results = movies.iloc[top_idx][['movieId','title']].copy()
    results['score'] = cosine_similarities[top_idx]
    return results.reset_index(drop=True)

def _to_dense_2d_array(vec):

    if hasattr(vec, "toarray"):
        arr = vec.toarray()

    elif hasattr(vec, "A"):
        arr = np.asarray(vec.A)
    else:
        arr = np.asarray(vec)

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr

def recommend_for_user_by_picked_titles(picked_titles, movies, tfidf_matrix, topn=10):

    idxs = []
    for t in picked_titles:
        m = movies[movies['title'].str.lower().str.contains(t.lower(), na=False)]
        if not m.empty:
            idxs.append(m.index[0])
        else:
            print(f"Uwaga: nie znaleziono tytułu pasującego do: '{t}'")
    if not idxs:
        print("Żaden z podanych tytułów nie został znaleziony.")
        return pd.DataFrame()
   
    user_vec = tfidf_matrix[idxs].mean(axis=0)  
    user_vec = _to_dense_2d_array(user_vec)     
    cosine_similarities = linear_kernel(user_vec, tfidf_matrix).flatten()
  
    mask = np.ones(len(movies), dtype=bool)
    mask[idxs] = False
    candidate_idx = np.where(mask)[0]
    top_idx_relative = cosine_similarities[candidate_idx].argsort()[::-1][:topn]
    top_idx = candidate_idx[top_idx_relative]
    results = movies.iloc[top_idx][['movieId','title']].copy()
    results['score'] = cosine_similarities[top_idx]
    return results.reset_index(drop=True)

def build_item_user_matrix(ratings):
    """
    Buduje macierz film x użytkownik (item-based CF)
    """
    item_user = ratings.pivot_table(
        index='movieId',
        columns='userId',
        values='rating',
        fill_value=0
    )
    return item_user


def item_based_recommendations(
    picked_movie_ids,
    item_user_matrix,
    movies,
    topn=10
):
    """
    Collaborative filtering (item-based)
    """
    if not picked_movie_ids:
        return pd.DataFrame()


    sim_matrix = cosine_similarity(item_user_matrix)

    sim_df = pd.DataFrame(
        sim_matrix,
        index=item_user_matrix.index,
        columns=item_user_matrix.index
    )


    scores = sim_df[picked_movie_ids].mean(axis=1)

 
    scores = scores.drop(index=picked_movie_ids, errors='ignore')

    top_ids = scores.sort_values(ascending=False).head(topn)

    results = movies[movies['movieId'].isin(top_ids.index)].copy()
    results['score_cf'] = results['movieId'].map(top_ids)

    return results.sort_values('score_cf', ascending=False).reset_index(drop=True)

def hybrid_recommendations(
    picked_titles,
    movies,
    ratings,
    movies_cb,
    tfidf_matrix,
    topn=10,
    alpha=0.7
):
    # CONTENT-BASED
    content_res = recommend_for_user_by_picked_titles(
        picked_titles, movies_cb, tfidf_matrix, topn=topn*2
    )
    if content_res.empty:
        return pd.DataFrame(columns=['movieId','title','score'])

    # COLLABORATIVE FILTERING
    item_user = build_item_user_matrix(ratings)
    picked_ids = movies[
        movies['title'].str.lower().isin([t.lower() for t in picked_titles])
    ]['movieId'].tolist()
    cf_res = item_based_recommendations(picked_ids, item_user, movies, topn=topn*2)

    # SPRAWDZENIE KOLUMN WYNIKÓW CF
    for col in ['movieId', 'score_cf', 'title']:
        if col not in cf_res.columns:
            if col == 'title':
                cf_res[col] = pd.Series([None]*len(cf_res))
            else:
                cf_res[col] = pd.Series([0]*len(cf_res))

    # ŁĄCZENIE WYNIKÓW
    hybrid = pd.merge(
        content_res,
        cf_res[['movieId','score_cf']],
        on='movieId',
        how='outer'
    )

    # DODANIE TYTUŁÓW JEŚLI BRAK
    if 'title' not in hybrid.columns or hybrid['title'].isnull().all():
        hybrid = hybrid.merge(
            movies[['movieId','title']],
            on='movieId',
            how='left'
        )

    # FINALNY SCORE
    hybrid['score'] = (
        alpha * hybrid.get('score', 0).fillna(0)
        + (1 - alpha) * hybrid.get('score_cf', 0).fillna(0)
    )

    # RETURN TOP-N (z movieId)
    return (
        hybrid[['movieId','title','score']]
        .sort_values('score', ascending=False)
        .head(topn)
        .reset_index(drop=True)
    )


def statistic_embedding_recommendations(picked_titles, movies, ratings, topn=10, embedding_size=8, random_seed=42):
    """
    - picked_titles: lista tytułów wybranych przez użytkownika (częściowe dopasowanie)
    - movies, ratings: oryginalne dane
    - topn: liczba rekomendacji
    """

    # Przygotowanie map filmów
    movies_ids = movies['movieId'].unique()
    movie_map = {m: i for i, m in enumerate(movies_ids)}
    n_movies = len(movies_ids)

    # Inicjalizacja embeddingów filmów (randomowe wektory, niewielkie wartości)
    np.random.seed(random_seed)
    V = np.random.normal(0, 0.01, size=(n_movies, embedding_size))  # embeddingi filmów

    # Znajdź ID wybranych filmów
    picked_ids = []
    for t in picked_titles:
        m = movies[movies['title'].str.lower().str.contains(t.lower(), na=False)]
        if not m.empty:
            picked_ids.append(m.iloc[0]['movieId'])

    if not picked_ids:
        return pd.DataFrame()

    # Średni embedding 
    picked_idx = [movie_map[mid] for mid in picked_ids]
    user_vec = V[picked_idx].mean(axis=0)

    # Oblicz podobieństwo (cosine similarity)

    V_norm = V / np.linalg.norm(V, axis=1, keepdims=True)
    user_vec_norm = user_vec / np.linalg.norm(user_vec)

    scores = V_norm @ user_vec_norm 
    recommended_idx = np.argsort(scores)[::-1]


    recommended_idx = [i for i in recommended_idx if movies_ids[i] not in picked_ids][:topn]

    results = movies[movies['movieId'].isin(movies_ids[recommended_idx])].copy()
    results['score_dl'] = scores[recommended_idx]

    return results[['title', 'score_dl']].sort_values('score_dl', ascending=False).reset_index(drop=True)




if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Recommendation 4.0 - EDA + TopN + Content-based (TF-IDF)")
    parser.add_argument("--download", action="store_true", help="Pobrać ml-latest-small z internetu (domyślnie true jeśli brak katalogu).")
    parser.add_argument("--data-dir", type=str, default=DATA_DIR, help="Katalog z wypakowanym ml-latest-small")
    parser.add_argument("--topn", type=int, default=10, help="Ile elementów w Top-N")
    parser.add_argument("--min-ratings", type=int, default=10, help="Minimalna liczba ocen przy Top-N najwyżej ocenianych")
    parser.add_argument("--save-joblib", action="store_true", help="Zapisz content model do pliku joblib")
    args = parser.parse_args()

    if args.download or not os.path.exists(args.data_dir):
        download_and_extract(target_dir=args.data_dir)

    movies, ratings, tags = load_dfs(data_dir=args.data_dir)
    # EDA i statystyki
    basic_stats(movies, ratings, tags, top_n=10)

    # Top-N najpopularniejszych
    print("\nTop", args.topn, "najpopularniejszych filmów (liczba ocen):")
    print(top_n_popular(ratings, movies, n=args.topn).to_string(index=False))

    # Top-N najwyżej ocenianych
    print("\nTop", args.topn, "najwyżej ocenianych filmów (min_ratings={}):".format(args.min_ratings))
    print(top_n_highest_avg(ratings, movies, n=args.topn, min_ratings=args.min_ratings).to_string(index=False))

    # Content-based 
    print("\nBuduję macierz content-based (TF-IDF na genres+tags+title)...")
    movies_cb, tfidf_matrix, tf = build_content_matrix(movies, tags)
    print("Gotowe. Przykład: filmy podobne do 'Toy Story':")
    sim = get_similar_movies_by_title("Toy Story", movies_cb, tfidf_matrix, topn=8)
    if not sim.empty:
        print(sim.to_string(index=False))
    else:
        print("Brak dopasowań dla 'Toy Story'.")

    print("\nPrzykład rekomendacji dla użytkownika, który podał 2 ulubione filmy:")
    picked = ["Toy Story", "Godfather"]
    recs = recommend_for_user_by_picked_titles(picked, movies_cb, tfidf_matrix, topn=10)
    if not recs.empty:
        print(recs.to_string(index=False))
    else:
        print("Brak rekomendacji dla podanych tytułów.")


    if args.save_joblib:
        joblib.dump((movies_cb, tfidf_matrix, tf), os.path.join(args.data_dir, "content_model_joblib.pkl"))
        print("\nZapisano content-based model do content_model_joblib.pkl")

    print("\nPrzykład rekomendacji statystycznej (prosty model embeddingowy):")
    picked = ["Toy Story", "Godfather"]
    recs_dl = statistic_embedding_recommendations(picked, movies, ratings, topn=10)
    if not recs_dl.empty:
        print(recs_dl.to_string(index=False))
    else:
        print("Brak rekomendacji dla podanych tytułów.")