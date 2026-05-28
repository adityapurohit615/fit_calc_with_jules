import pandas as pd
from typing import List, Dict, Any
from rapidfuzz import process, fuzz

DATASET_PATH = "Cleaned_Indian_Food_Dataset.csv"
_df = None

def _load_data():
    global _df
    if _df is None:
        try:
            _df = pd.read_csv(DATASET_PATH)
        except Exception:
            _df = pd.DataFrame()

def _parse_list(val) -> List[str]:
    if pd.isna(val):
        return []
    if isinstance(val, str):
        return [item.strip().lower() for item in val.split(',')]
    return []

def _parse_numeric(val):
    if pd.isna(val):
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None

def query_dishes(query: List[str], max_results: int = 50) -> List[Dict[str, Any]]:
    """
    Retrieve matching dishes based on ingredient query using exact token overlap and fuzzy scoring.
    """
    _load_data()
    if _df is None or _df.empty:
        return []

    normalized_query = [q.strip().lower() for q in query if q.strip()]
    if not normalized_query:
        return []

    results = []

    for _, row in _df.iterrows():
        ingredients_list = _parse_list(row.get('ingredients'))

        match_score = 0
        matched_count = 0

        for q in normalized_query:
            if not ingredients_list:
                continue

            # Exact match
            if q in ingredients_list:
                match_score += 100
                matched_count += 1
            else:
                # Fuzzy match
                best_match = process.extractOne(q, ingredients_list, scorer=fuzz.WRatio)
                if best_match and best_match[1] >= 80:
                    match_score += best_match[1]
                    matched_count += 1

        # Only include if there is at least some match
        if matched_count > 0:
            item = {
                "id": row.get('id', None),
                "name": row.get('name', None),
                "ingredients": ingredients_list,
                "protein_g": _parse_numeric(row.get('protein_g')),
                "calories": _parse_numeric(row.get('calories')),
                "saturated_fat_g": _parse_numeric(row.get('saturated_fat_g')),
                "tags": _parse_list(row.get('tags')),
                "prep_time_min": _parse_numeric(row.get('prep_time_min')),
                "steps": None if pd.isna(row.get('steps')) else str(row.get('steps'))
            }
            results.append((match_score, item))

    # Sort by descending match score
    results.sort(key=lambda x: x[0], reverse=True)

    # Return top max_results items without the score
    return [item for score, item in results[:max_results]]
