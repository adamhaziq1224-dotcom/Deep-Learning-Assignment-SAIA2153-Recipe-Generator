"""Owner: Adam. Run: python adam_app.py --model models/baseline"""
import argparse

import gradio as gr

from zaed_generate import InputError, RecipeModel, coverage

WARNING = ("AI generated recipes can be wrong or unsafe. Check cooking times, make sure meat "
           "is cooked through, and check ingredients for allergies and dietary rules.")


def build(model):
    def run(text, temperature):
        try:
            recipe, items = model.generate_recipe(text, temperature)
        except InputError as error:
            return "", f"⚠️ {error}"
        used, missing = coverage(recipe, items)
        note = f"Used {len(used)} of {len(items)} ingredients."
        if missing:
            note += " Not mentioned: " + ", ".join(missing)
        return recipe, note

    with gr.Blocks(title="ResipiBuddy") as demo:
        gr.Markdown("# 🍳 ResipiBuddy\nType 2 to 15 ingredients in English, separated by commas.")
        ingredients = gr.Textbox(label="Your ingredients", placeholder="chicken, rice, garlic")
        temperature = gr.Slider(0.2, 1.2, value=0.7, step=0.1,
                                label="Creativity (higher is more surprising)")
        button = gr.Button("Generate recipe", variant="primary")
        note = gr.Markdown()
        recipe = gr.Textbox(label="Recipe", lines=16)
        gr.Markdown(f"**Please note:** {WARNING}")
        gr.Examples(["chicken, rice, garlic, soy sauce", "eggs, milk, flour, sugar"], ingredients)
        button.click(run, [ingredients, temperature], [recipe, note])
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/baseline")
    build(RecipeModel(parser.parse_args().model)).launch()
