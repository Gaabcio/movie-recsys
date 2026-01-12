import os
import re
import joblib
import streamlit as st
import pandas as pd
import plotly.express as px

from recommendation import (
    download_and_extract,
    load_dfs,
    build_content_matrix,
    top_n_popular,
    top_n_highest_avg,
    get_similar_movies_by_title,
    recommend_for_user_by_picked_titles,
    hybrid_recommendations,
    deep_learning_recommendations,
)

st.set_page_config(
    page_title="MovieLens system rekomendacji",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main {background-color: #ffffff;}
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
    }
    h1, h2, h3 {color: #1f2937;}
    </style>
    """, unsafe_allow_html=True)

st.title("MovieLens Content-based Recommender")
st.markdown(
    "System rekomendacji filmowych. Wybierz filmy, które lubisz, lub wyszukaj konkretny tytuł, "
    "aby znaleźć podobne produkcje."
)

# Panel boczny
with st.sidebar:
    st.header("Konfiguracja Top-N")
    
    st.subheader("Dane")
    data_dir = st.text_input("Katalog danych", value="ml-latest-small")
    download = st.checkbox("Pobierz dane jeśli brak", value=False)
    btn_load = st.button("Wczytaj dane", type="primary")
    
    st.markdown("---")
    st.subheader("Parametry Top-N")
    topn = st.number_input("Liczba filmów w rankingach", min_value=5, max_value=100, value=10)
    min_ratings = st.number_input("Min. ocen (dla średniej)", min_value=1, max_value=1000, value=10)

# Sprawdzenie czy pliki istnieją
def data_files_exist(target_dir):
    required = ["movies.csv", "ratings.csv"]
    return all(os.path.exists(os.path.join(target_dir, f)) for f in required)

# Cacheowanie pobierania danych
@st.cache_data(show_spinner=False)
def cached_download_and_extract(do_download, target_dir):
    if do_download or not data_files_exist(target_dir):
        download_and_extract(target_dir=target_dir)
    return True

# Cacheowanie wczytywania dataframów
@st.cache_data(show_spinner=False)
def cached_load_dfs(target_dir):
    return load_dfs(data_dir=target_dir)

# Cacheowanie budowy macierzy
@st.cache_data(show_spinner=False)
def cached_build_content_matrix(movies_df, tags_df):
    return build_content_matrix(movies_df, tags_df)

# Wczytywanie danych
movies = ratings = tags = None
should_load = btn_load or data_files_exist(data_dir)

if should_load:
    try:
        if btn_load:
            with st.spinner("Pobieranie i ładowanie danych..."):
                cached_download_and_extract(download, data_dir)
        
        if data_files_exist(data_dir):
            movies, ratings, tags = cached_load_dfs(data_dir)
            if btn_load:
                st.toast("Dane wczytane pomyślnie!", icon="✅")
        else:
            if btn_load:
                st.error(f"Brak plików w '{data_dir}'. Zaznacz 'Pobierz dane' w pasku bocznym.")
    except Exception as e:
        st.error(f"Błąd ładowania danych: {e}")

# Budowanie modelu
movies_cb = tfidf_matrix = tf = None
model_ready = False

if movies is not None:
    try:
        # Używamy pustego dataframe jeśli nie ma tagów
        tags_to_use = tags if tags is not None else pd.DataFrame()
        movies_cb, tfidf_matrix, tf = cached_build_content_matrix(movies, tags_to_use)
        model_ready = True
    except Exception:
        model_ready = False

if movies is None:
    st.info("👈 Zacznij od wczytania danych w menu bocznym.")
else:
    all_titles_sorted = sorted(movies['title'].unique().tolist())
    
    tab1, tab2, tab3 = st.tabs(["Dashboard danych", "Wyszukiwarka filmów", "Rekomendacje dla Ciebie"])
    
    # Widok ze statystykami
    with tab1:
        st.subheader("Statystyki bazy")
        
        # Metryki na górze
        c1, c2, c3 = st.columns(3)
        c1.metric("Filmy", f"{len(movies):,}")
        c2.metric("Oceny", f"{len(ratings):,}")
        c3.metric("Tagi", f"{len(tags):,}" if tags is not None else "0")
        
        col_chart1, col_chart2 = st.columns(2)
        
        # Wykres rozkładu ocen
        with col_chart1:
            st.markdown("#### Rozkład ocen")
            rating_counts = ratings['rating'].value_counts().sort_index().reset_index()
            rating_counts.columns = ['Ocena', 'Liczba']
            
            fig_ratings = px.bar(rating_counts, x='Ocena', y='Liczba', 
                               text_auto=True, template="plotly_white")
            fig_ratings.update_traces(marker_color='#2563eb')
            st.plotly_chart(fig_ratings, use_container_width=True)
        
        # Wykres gatunków
        with col_chart2:
            st.markdown("#### Najczęstsze gatunki")
            # Rozdzielamy gatunki
            all_genres = movies["genres"].fillna("").str.split("|").explode()
            genre_counts = all_genres[all_genres != ""].value_counts().head(10).reset_index()
            genre_counts.columns = ['Gatunek', 'Liczba Filmów']
            
            fig_genres = px.pie(genre_counts, names='Gatunek', 
                              values='Liczba Filmów', hole=0.4,
                              template="plotly_white",
                              color_discrete_sequence=px.colors.qualitative.Bold)
            st.plotly_chart(fig_genres, use_container_width=True)
        
        st.markdown("---")
        
        # Ranking najpopularniejszych i najwyżej ocenianych filmów
        col_list1, col_list2 = st.columns(2)
        
        with col_list1:
            st.markdown(f"#### Top {topn} względem popularności")
            try:
                top_pop = top_n_popular(ratings, movies, n=topn)
                # Dodajemy gatunki jeśli nie ma
                if 'genres' not in top_pop.columns:
                    top_pop = top_pop.merge(movies[['movieId', 'genres']], on='movieId', how='left')
                
                display_pop = top_pop.rename(columns={
                    'count': 'Liczba ocen', 
                    'title': 'Tytuł', 
                    'genres': 'Gatunek'
                })
                st.dataframe(display_pop[['Tytuł', 'Liczba ocen', 'Gatunek']], 
                           hide_index=True, use_container_width=True)
            except Exception as e:
                st.warning(f"Błąd: {e}")
        
        with col_list2:
            st.markdown(f"#### Top {topn} względem wysokości średniej ocen")
            try:
                top_high = top_n_highest_avg(ratings, movies, n=topn, min_ratings=min_ratings)
                display_high = top_high.rename(columns={
                    'mean_rating': 'Średnia', 
                    'count': 'Liczba ocen', 
                    'title': 'Tytuł'
                })
                st.dataframe(
                    display_high[['Tytuł', 'Średnia', 'Liczba ocen']].style.format({"Średnia": "{:.2f}"}),
                    hide_index=True, use_container_width=True
                )
            except Exception as e:
                st.warning(f"Błąd: {e}")
    
    # Wyszukiwarka do podobnych filmów
    with tab2:
        st.subheader("Wyszukiwarka podobnych filmów")
        
        if not model_ready:
            st.warning("Model nie jest gotowy. Upewnij się, że dane są wczytane.")
        else:
            selected_search_title = st.selectbox(
                "Wybierz film z listy (zacznij pisać, aby wyszukać):",
                options=[""] + all_titles_sorted,
                index=0
            )
            
            sim_topn = st.slider("Ile wyników pokazać?", 1, 20, 8)
            
            if selected_search_title:
                # Pomijamy znaki specjalne
                safe_search_title = re.escape(selected_search_title)
                results = get_similar_movies_by_title(safe_search_title, movies_cb, 
                                                     tfidf_matrix, topn=int(sim_topn))
                
                if results is None or results.empty:
                    st.warning("Nie znaleziono dopasowań (sprawdź czy tytuł nie zawiera znaków specjalnych).")
                else:
                    st.success(f"Jeśli lubisz **{selected_search_title}**, sprawdź te filmy:")
                    
                    if 'genres' not in results.columns:
                        results = results.merge(movies[['movieId', 'genres']], on='movieId', how='left')
                    
                    # Formatujemy score jako procenty
                    display_res = results.copy()
                    display_res['score'] = (display_res['score'] * 100).astype(str).str[:4] + "%"
                    display_res = display_res.rename(columns={
                        'title': 'Tytuł', 
                        'genres': 'Gatunki', 
                        'score': 'Podobieństwo'
                    })
                    
                    st.dataframe(display_res[['Tytuł', 'Gatunki', 'Podobieństwo']], 
                               hide_index=True, use_container_width=True)
    
    # Rekomenadacje na podstawei filmów użytkownika
    with tab3:
        st.subheader("Spersonalizowane rekomendacje")
        
        if not model_ready:
            st.warning("Model nie jest gotowy.")
        else:
            st.markdown("Wybierz kilka filmów, które dobrze oceniasz, a system znajdzie wspólny mianownik.")
            
            # Wybór metody rekomendacji
            rec_type = st.radio(
                "Wybierz metodę rekomendacji:",
                ("Content-based", "Hybrid", "Deep Learning (embedding)"),
                index=0
            )
            
            # Przygotowujemy liste filmów od najpopularniejszych
            try:
                pop_ids = top_n_popular(ratings, movies_cb, n=500)['movieId'].tolist()
                popular_titles = movies[movies['movieId'].isin(pop_ids)]['title'].tolist()
                other_titles = [t for t in all_titles_sorted if t not in popular_titles]
                dropdown_options = popular_titles + other_titles
            except:
                dropdown_options = all_titles_sorted
            
            picked = st.multiselect(
                "Twoje ulubione filmy:",
                options=dropdown_options,
                placeholder="Wybierz filmy..."
            )
            
            rec_topn = st.number_input("Ile rekomendacji wyświetlić?", 5, 50, 10, key='rec_num')
            
            if st.button("Generuj rekomendacje", type="primary"):
                if not picked:
                    st.warning("Musisz wybrać przynajmniej jeden film.")
                else:
                    # Pomijanie znaków specjalnych
                    safe_picked = [re.escape(t) for t in picked]
                    
                    # Deep learning
                    if rec_type == "Deep Learning (embedding)":
                        recs_dl = deep_learning_recommendations(safe_picked, movies, ratings, 
                                                               topn=int(rec_topn))
                        
                        if recs_dl.empty:
                            st.info("Brak rekomendacji DL dla wybranych tytułów.")
                        else:
                            st.subheader("Rekomendacje Deep Learning (embedding)")
                            for i, row in recs_dl.iterrows():
                                col_a, col_b = st.columns([3, 1])
                                col_a.write(f"**Tytuł:** {row['title']}")
                                col_b.metric("Score DL", f"{row['score_dl'] * 100:.1f}%")
                    
                    # Content-based lub Hybrid
                    else:
                        if rec_type == "Hybrid":
                            recs = hybrid_recommendations(safe_picked, movies, ratings, 
                                                        movies_cb, tfidf_matrix, 
                                                        topn=int(rec_topn), alpha=0.7)
                        else:
                            recs = recommend_for_user_by_picked_titles(safe_picked, movies_cb, 
                                                                      tfidf_matrix, 
                                                                      topn=int(rec_topn))
                        
                        if recs is None or recs.empty:
                            st.error("Nie udało się wygenerować rekomendacji. Może wybrano zbyt niszowe tytuły?")
                        else:
                            # Dodawnie gatunków jeśli nie ma
                            if 'genres' not in recs.columns:
                                recs = recs.merge(movies[['movieId', 'genres']], on='movieId', how='left')
                            
                            st.subheader("Polecane dla Ciebie:")
                            for i, row in recs.iterrows():
                                score_val = row.get('score', 0.0)
                                with st.expander(f"#{i + 1} {row['title']}"):
                                    col_a, col_b = st.columns([3, 1])
                                    col_a.write(f"**Gatunek:** {row.get('genres', 'Brak')}")
                                    col_b.metric("Podobieństwo", f"{score_val * 100:.1f}%")