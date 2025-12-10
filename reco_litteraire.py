# ============================================================
#  Système de Recommandation Littéraire - SBERT + GenAI
#  Fonctionnalités :
#    - Questionnaire utilisateur (échelle Likert)
#    - Embeddings SBERT
#    - Enrichissement GenAI des requêtes courtes
#    - Top 3 recommandations pondérées
#    - Synthèse personnalisée GenAI
# ============================================================

import os
from data_cleaning import load_and_clean_dataset
from embeddings import load_sbert_and_embeddings
from preferences import (
    collect_user_preferences, 
    build_query_from_preferences,
    recommend_books as recommend_books_with_preferences,
    generate_personalized_summary,
    display_results as display_results_detailed
)
from genai import enrich_short_query


def _read_dotenv(path=".env"):
    """Simple .env parser: returns dict of key->value."""
    result = {}
    if not os.path.exists(path):
        return result
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            result[k] = v
    return result


def main():
    print("\n" + "="*80)
    print("  SYSTEME DE RECOMMANDATION LITTERAIRE - SBERT + GenAI")
    print("="*80)

    # Configuration GenAI - Lecture depuis .env puis variable d'environnement
    env_vars = _read_dotenv(".env")
    genai_key = env_vars.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")

    if genai_key:
        print(f"\n[CONFIG] GenAI activé (Google Gemini) - Clé: {genai_key[:20]}...")
    else:
        print("\n[CONFIG] Mode sans GenAI (scoring pur)")

    # Étape 1 : Questionnaire utilisateur
    print("\n" + "="*80)
    print("ETAPE 1 : COLLECTE DES PREFERENCES")
    print("="*80)
    preferences = collect_user_preferences()

    # Étape 2 : Chargement du référentiel
    print("\n" + "="*80)
    print("ETAPE 2 : CHARGEMENT DU REFERENTIEL")
    print("="*80)
    df = load_and_clean_dataset()

    # Étape 3 : Embeddings SBERT
    print("\n" + "="*80)
    print("ETAPE 3 : MODELISATION SEMANTIQUE (SBERT)")
    print("="*80)
    model, embeddings = load_sbert_and_embeddings(df)

    # Étape 4 : Construction de la requête
    print("\n" + "="*80)
    print("ETAPE 4 : CONSTRUCTION DE LA REQUETE")
    print("="*80)
    query_text = build_query_from_preferences(preferences)
    print(f"\n[Requête initiale] {query_text[:200]}...")

    # Enrichissement GenAI si nécessaire
    if genai_key:
        query_text = enrich_short_query(query_text, use_genai=True, api_key=genai_key)

    # Étape 5 : Recommandations Top 3
    print("\n" + "="*80)
    print("ETAPE 5 : CALCUL DES RECOMMANDATIONS (TOP 3)")
    print("="*80)
    recommendations, query_text = recommend_books_with_preferences(
        preferences, df, model, embeddings,
        top_k=3,
        use_genai=bool(genai_key),
        api_key=genai_key
    )

    # Étape 6 : Synthèse GenAI
    summary = None
    if genai_key:
        print("\n" + "="*80)
        print("ETAPE 6 : GENERATION DE LA SYNTHESE (GenAI)")
        print("="*80)
        summary = generate_personalized_summary(
            preferences, recommendations, query_text,
            api_key=genai_key
        )
        print(f"\n[DEBUG] Synthèse générée : {summary[:100] if summary else 'None'}...")
    else:
        print("\n[INFO] Synthèse GenAI désactivée - GEMINI_API_KEY non définie")

    # Affichage final
    display_results_detailed(preferences, recommendations, summary)

    print("\n" + "="*80)
    print("[SUCCESS] ANALYSE TERMINEE")
    print("="*80)


if __name__ == "__main__":
    main()