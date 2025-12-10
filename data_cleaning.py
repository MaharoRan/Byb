import pandas as pd


def load_and_clean_dataset(path="Book_Dataset_1.csv"):
    df = pd.read_csv(path, sep=";", encoding="latin1")

    # Nettoyage de base
    df = df.drop_duplicates()
    df = df.dropna(subset=["Title", "Book_Description"])

    def clean(text):
        return str(text).strip().lower() if pd.notna(text) else ""

    # Normaliser champs
    df["title_clean"] = df["Title"].apply(clean)
    df["desc_clean"] = df["Book_Description"].apply(clean)
    if "Category" in df.columns:
        df["genre_clean"] = df["Category"].apply(clean)
    else:
        df["genre_clean"] = ""

    # Regrouper catégories similaires
    category_mapping = {
        # Fiction genres
        'fiction': 'fiction',
        'historical fiction': 'fiction',
        'womens fiction': 'fiction',
        'adult fiction': 'fiction',
        'contemporary fiction': 'fiction',

        # Sci-fi & Fantasy
        'fantasy': 'fantasy_scifi',
        'science fiction': 'fantasy_scifi',
        'paranormal': 'fantasy_scifi',

        # Mystery & Thriller
        'mystery': 'mystery_thriller',
        'thriller': 'mystery_thriller',
        'crime': 'mystery_thriller',
        'suspense': 'mystery_thriller',

        # Romance genres
        'romance': 'romance',
        'historical romance': 'romance',

        # Young readers
        'young adult': 'young_adult',
        'childrens': 'childrens',

        # Non-fiction categories
        'nonfiction': 'nonfiction',
        'biography': 'nonfiction',
        'autobiography': 'nonfiction',
        'history': 'nonfiction',
        'philosophy': 'nonfiction',

        # Arts & Literature
        'poetry': 'poetry_literature',
        'classics': 'poetry_literature',
        'novels': 'poetry_literature',

        # Visual arts
        'sequential art': 'sequential_art',
        'comics': 'sequential_art',
        'graphic novels': 'sequential_art',

        # Practical
        'food and drink': 'lifestyle',
        'cookbooks': 'lifestyle',
        'health': 'lifestyle',
        'self help': 'lifestyle',
        'parenting': 'lifestyle',

        # Academic
        'science': 'academic',
        'business': 'academic',
        'psychology': 'academic',
        'politics': 'academic',
        'academic': 'academic',

        # Other
        'horror': 'horror',
        'humor': 'humor',
        'travel': 'travel',
        'music': 'arts',
        'art': 'arts',
        'cultural': 'arts',
        'spirituality': 'spirituality',
        'religion': 'spirituality',
        'christian': 'spirituality',
    }

    df['category_grouped'] = df['genre_clean'].map(lambda x: category_mapping.get(x, 'other'))

    # Garder seulement les catégories avec suffisamment d'exemples
    min_books = 20
    grouped_counts = df['category_grouped'].value_counts()
    valid_categories = grouped_counts[grouped_counts >= min_books].index
    df = df[df['category_grouped'].isin(valid_categories)].reset_index(drop=True)

    # Texte complet utilisé pour les embeddings
    df["text_full"] = (
        df["title_clean"].fillna("") + ". " +
        df["genre_clean"].fillna("") + ". " +
        df["desc_clean"].fillna("")
    )

    return df
