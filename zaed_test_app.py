"""Owner: Zaed. The three scenarios in Task D(i). Run: python zaed_test_app.py models/baseline"""
import sys

from zaed_generate import InputError, RecipeModel, coverage

CASES = {
    "normal": "chicken, rice, garlic",
    "challenging": "tempeh, coconut milk, lemongrass, chocolate",
    "invalid": "123, ???",
}

model = RecipeModel(sys.argv[1] if len(sys.argv) > 1 else "models/baseline")
for name, text in CASES.items():
    print(f"\n=== {name}: {text}")
    try:
        recipe, items = model.generate_recipe(text)
        print(recipe)
        print("Missing ingredients:", coverage(recipe, items)[1])
    except InputError as error:
        print("Rejected:", error)
