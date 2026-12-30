"""Owner: Zaed. Input checking and real model inference."""
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import format_prompt


class InputError(ValueError):
    pass


def parse_ingredients(text):
    items = [i.strip().lower() for i in re.split(r"[,\n]", text or "") if i.strip()]
    items = list(dict.fromkeys(items))
    if len(items) < 2:
        raise InputError("Enter at least two ingredients, separated by commas.")
    if len(items) > 15:
        raise InputError("Enter no more than 15 ingredients.")
    bad = [i for i in items if len(i) > 40 or not re.fullmatch(r"[a-z][a-z '\-]*", i)]
    if bad:
        raise InputError("Use ingredient names with English letters only. Please check: "
                         + ", ".join(bad))
    return items


class RecipeModel:
    def __init__(self, path):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path).to(self.device).eval()

    def generate_recipe(self, text, temperature=0.7, max_new_tokens=250):
        items = parse_ingredients(text)
        enc = self.tokenizer(format_prompt(items), return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=True,
                temperature=temperature, top_p=0.9, repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id)
        new_tokens = output[0][enc["input_ids"].shape[1]:]
        recipe = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return recipe, items


def coverage(recipe, items):
    """Which of the user's ingredients actually appear in the recipe."""
    text = recipe.lower()
    used = [i for i in items if re.search(rf"\b{re.escape(i)}", text)]
    return used, [i for i in items if i not in used]
