import argparse
import json
import re
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from rapidfuzz import process, fuzz
from agent.subagent import query_dishes

class NutritionOutput(BaseModel):
    protein_g: Optional[float]
    calories: Optional[float]

class OrchestratorOutput(BaseModel):
    selected: Optional[Dict[str, Any]]
    matched_ingredients: List[str]
    missing_ingredients: List[str]
    substitutions: Dict[str, List[str]]
    nutrition: NutritionOutput
    confidence: float
    explanation: str

# Simple synonyms map
SYNONYMS = {
    "potatoes": "potato",
    "tomatoes": "tomato",
    "onions": "onion",
    "chicken breast": "chicken"
}

def normalize_ingredients(text: str) -> List[str]:
    # Very basic normalization: lowercase, split by comma, strip spaces
    # Removing common quantity words or specific processing could be expanded
    raw_ingredients = [ing.strip().lower() for ing in text.split(',')]

    normalized = []
    for ing in raw_ingredients:
        # basic singularize/plural mapping
        if ing in SYNONYMS:
            ing = SYNONYMS[ing]
        if ing:
            normalized.append(ing)

    return normalized

def score_dish(dish: Dict[str, Any], user_ingredients: List[str]) -> Dict[str, Any]:
    dish_ingredients = dish.get('ingredients', [])

    # Calculate match ratio
    matched = []
    missing = []

    for ding in dish_ingredients:
        match = process.extractOne(ding, user_ingredients, scorer=fuzz.WRatio)
        if match and match[1] >= 80:
            matched.append(ding)
        else:
            missing.append(ding)

    total = len(dish_ingredients) if dish_ingredients else 1
    ingredient_match_ratio = len(matched) / total
    missing_count = len(missing)

    # Protein score
    protein_g = dish.get('protein_g')
    if protein_g is None:
        protein_g = 0
    protein_score = min(protein_g / 30.0, 1.0)

    # Health penalty
    calories = dish.get('calories') or 0
    sat_fat = dish.get('saturated_fat_g') or 0

    health_penalty = 0.0
    if calories > 700:
        health_penalty += min((calories - 700) / 500, 1.0) * 0.5
    if sat_fat > 10:
        health_penalty += min((sat_fat - 10) / 10, 1.0) * 0.5

    health_penalty = min(health_penalty, 1.0)

    final_score = 0.55 * ingredient_match_ratio + 0.35 * protein_score - 0.10 * health_penalty

    return {
        "dish": dish,
        "score": final_score,
        "ingredient_match_ratio": ingredient_match_ratio,
        "missing_count": missing_count,
        "protein_g": protein_g,
        "matched": matched,
        "missing": missing,
        "prep_time": dish.get("prep_time_min") or 9999,
        "tags": dish.get("tags", [])
    }

def orchestrate(user_input: str) -> OrchestratorOutput:
    normalized_input = normalize_ingredients(user_input)

    candidates = query_dishes(normalized_input, max_results=50)

    if not candidates:
        return OrchestratorOutput(
            selected=None,
            matched_ingredients=[],
            missing_ingredients=[],
            substitutions={},
            nutrition=NutritionOutput(protein_g=None, calories=None),
            confidence=0.0,
            explanation="No matching dishes found."
        )

    scored_candidates = []
    for candidate in candidates:
        scored = score_dish(candidate, normalized_input)
        scored_candidates.append(scored)

    # Apply filters
    filtered_candidates = []
    for sc in scored_candidates:
        match_ratio_ok = sc['ingredient_match_ratio'] >= 0.6 or sc['missing_count'] <= 2

        # protein_g >= 12 or deprioritize (not strict filter out, but maybe we just sort it lower later, or filter here)
        # instruction says "protein_g>=12 or deprioritize; exclude unhealthy tags"

        tags_ok = True
        for tag in sc['tags']:
            if "unhealthy" in tag.lower():
                tags_ok = False
                break

        if match_ratio_ok and tags_ok:
            filtered_candidates.append(sc)

    if not filtered_candidates:
        # Fallback to unfiltered if none pass
        filtered_candidates = scored_candidates

    # Sort candidates
    # Tiebreakers: protein_g desc, missing_count asc, prep_time asc
    # We sort primarily by score
    filtered_candidates.sort(key=lambda x: (
        x['score'],
        x['protein_g'] >= 12, # boolean flag for priority
        x['protein_g'],
        -x['missing_count'],
        -x['prep_time']
    ), reverse=True)

    best_match = filtered_candidates[0]
    dish = best_match['dish']

    output = OrchestratorOutput(
        selected=dish,
        matched_ingredients=best_match['matched'],
        missing_ingredients=best_match['missing'],
        substitutions={}, # Placeholder for substitutions logic if needed
        nutrition=NutritionOutput(
            protein_g=dish.get('protein_g'),
            calories=dish.get('calories')
        ),
        confidence=min(max(best_match['score'] * 100, 0), 100),
        explanation=f"Best match found with score {best_match['score']:.2f}. Contains {len(best_match['matched'])} out of {len(dish.get('ingredients', []))} ingredients."
    )

    return output

def main():
    parser = argparse.ArgumentParser(description="Orchestrator Agent")
    parser.add_argument("--ingredients", type=str, required=True, help="Comma-separated ingredients")
    args = parser.parse_args()

    output = orchestrate(args.ingredients)

    print(f"Human-friendly recommendation: We recommend '{output.selected.get('name') if output.selected else 'Nothing'}'")
    print(f"Explanation: {output.explanation}")

    print("\nJSON Output:")
    print(output.model_dump_json(indent=2))

if __name__ == "__main__":
    main()
