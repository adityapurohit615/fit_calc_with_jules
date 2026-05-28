import unittest
from agent.subagent import query_dishes
from agent.orchestrator import normalize_ingredients, score_dish, orchestrate
import pandas as pd
import agent.subagent as subagent

class TestAgent(unittest.TestCase):

    def setUp(self):
        # We can set up a dummy dataframe for testing subagent
        subagent._df = pd.DataFrame([
            {
                "id": 1,
                "name": "Test Dish 1",
                "ingredients": "potato, tomato, onion",
                "protein_g": 10.0,
                "calories": 200.0,
                "saturated_fat_g": 2.0,
                "tags": "veg",
                "prep_time_min": 20,
                "steps": "Mix"
            },
            {
                "id": 2,
                "name": "Test Dish 2",
                "ingredients": "paneer, spices",
                "protein_g": 20.0,
                "calories": 400.0,
                "saturated_fat_g": 12.0,
                "tags": "veg, unhealthy",
                "prep_time_min": 30,
                "steps": "Cook"
            }
        ])

    def test_query_dishes(self):
        results = query_dishes(["potato"])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["name"], "Test Dish 1")

    def test_normalize_ingredients(self):
        normalized = normalize_ingredients("Potatoes, TOMATOES, random")
        self.assertIn("potato", normalized)
        self.assertIn("tomato", normalized)
        self.assertIn("random", normalized)

    def test_score_dish(self):
        dish = {
            "ingredients": ["potato", "tomato", "onion"],
            "protein_g": 15.0,
            "calories": 300,
            "saturated_fat_g": 5
        }
        user_ings = ["potato", "tomato"]
        scored = score_dish(dish, user_ings)
        self.assertAlmostEqual(scored['ingredient_match_ratio'], 2/3)
        self.assertEqual(scored['missing_count'], 1)
        self.assertAlmostEqual(scored['protein_g'], 15.0)

    def test_orchestrate(self):
        output = orchestrate("potato, tomato")
        self.assertIsNotNone(output.selected)
        self.assertEqual(output.selected["name"], "Test Dish 1")
        self.assertEqual(len(output.matched_ingredients), 2)
        self.assertEqual(len(output.missing_ingredients), 1)

if __name__ == '__main__':
    unittest.main()
