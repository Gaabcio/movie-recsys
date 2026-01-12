# 🎬 Movie Recommendation System

System rekomendacji filmów oparty na danych MovieLens, wykorzystujący różne algorytmy rekomendacyjne z interaktywnym interfejsem webowym.

## 📋 Opis projektu

MovieLens Content-based Recommender to system rekomendacji filmów, który umożliwia: 
- **Wyszukiwanie podobnych filmów** na podstawie wybranego tytułu
- **Rekomendacje personalizowane** oparte na filmach, które lubisz
- **Rankingi popularności** – najczęściej oceniane filmy
- **Rankingi najwyżej ocenianych** – filmy z najlepszymi średnimi ocenami
- **Wizualizacje danych** – interaktywne wykresy i statystyki

System wykorzystuje techniki content-based filtering oraz collaborative filtering, analizując gatunki filmów, tagi użytkowników i historię ocen.

## ✨ Funkcjonalności

- ✅ **Top-N najpopularniejszych filmów** – na podstawie liczby ocen
- ✅ **Top-N najwyżej ocenianych filmów** – z konfigurowalnymi progami minimalnej liczby ocen
- ✅ **Rekomendacje content-based** – wyszukiwanie podobnych filmów na podstawie gatunków i tagów
- ✅ **Rekomendacje dla użytkownika** – spersonalizowane sugestie na podstawie wybranych tytułów
- ✅ **Hybrydowe rekomendacje** – łączenie różnych metod
- ✅ **Deep learning recommendations** – zaawansowane modele uczenia głębokiego
- ✅ **Interaktywny interfejs Streamlit** – łatwy w obsłudze UI z wizualizacjami

## 🛠️ Technologie

- **Python** – język programowania
- **Streamlit** – framework do budowy interfejsu webowego
- **Pandas & NumPy** – przetwarzanie i analiza danych
- **Scikit-learn** – algorytmy machine learning (TF-IDF, cosine similarity)
- **Plotly** – interaktywne wizualizacje
- **Matplotlib & Seaborn** – wykresy statystyczne
- **Joblib** – serializacja modeli

## 📦 Instalacja

### Wymagania
- Python 3.8+
- pip

### Kroki instalacji

1. **Sklonuj repozytorium**
```bash
git clone https://github.com/Gaabcio/movie-recsys.git
cd movie-recsys
```

2. **Zainstaluj zależności**
```bash
pip install -r requirements.txt
```

3. **Uruchom aplikację**
```bash
streamlit run app.py
```

Aplikacja uruchomi się domyślnie pod adresem `http://localhost:8501`

## 📊 Dane

Projekt wykorzystuje zbiór danych **MovieLens** (ml-latest-small):
- ~9,700 filmów
- ~100,000 ocen
- ~3,600 tagów

Dane są automatycznie pobierane z [GroupLens](https://grouplens.org/datasets/movielens/) przy pierwszym uruchomieniu.

## Użycie

### Interfejs Streamlit

Po uruchomieniu aplikacji możesz: 

1. **Skonfigurować parametry** w panelu bocznym: 
   - Określić katalog danych
   - Ustawić liczbę rekomendowanych filmów (Top-N)
   - Wybrać minimalną liczbę ocen dla rankingów

2. **Przeglądać rankingi**:
   - Najpopularniejsze filmy
   - Najwyżej oceniane filmy

3. **Otrzymać rekomendacje**:
   - Wyszukaj film po tytule
   - Wybierz ulubione filmy
   - System zaproponuje podobne tytuły

### Moduł `recommendation. py`

Moduł zawiera funkcje do:
- `download_and_extract()` – pobieranie i rozpakowywanie danych MovieLens
- `load_dfs()` – wczytywanie dataframe'ów (movies, ratings, tags)
- `build_content_matrix()` – budowa macierzy TF-IDF dla content-based filtering
- `top_n_popular()` – ranking najpopularniejszych filmów
- `top_n_highest_avg()` – ranking najwyżej ocenianych filmów
- `get_similar_movies_by_title()` – znajdowanie podobnych filmów
- `recommend_for_user_by_picked_titles()` – personalizowane rekomendacje
- `hybrid_recommendations()` – rekomendacje hybrydowe
- `deep_learning_recommendations()` – zaawansowane rekomendacje z DL

## 📁 Struktura projektu

```
movie-recsys/
├── app.py                  # Główna aplikacja Streamlit
├── recommendation.py       # Moduł z algorytmami rekomendacyjnymi
├── requirements.txt        # Zależności projektu
├── . gitattributes         # Konfiguracja Git
└── ml-latest-small/       # Katalog z danymi (generowany automatycznie)
    ├── movies.csv
    ├── ratings.csv
    └── tags.csv
```
