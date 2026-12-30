"""Shared settings and prompt format. Used by every other file."""
import random

BASE_MODEL = "distilgpt2"
MAX_LENGTH = 384
SEED = 42


def format_prompt(ingredients):
    """ingredients: list of names, e.g. ['chicken', 'rice']"""
    return "Ingredients: " + ", ".join(ingredients) + "\nRecipe:\n"


def format_target(title, quantities, directions):
    lines = [f"Title: {title}", "You need:"]
    lines += [f"- {q}" for q in quantities]
    lines.append("Steps:")
    lines += [f"{i}. {step}" for i, step in enumerate(directions, 1)]
    return "\n".join(lines)


def set_seed(seed=SEED):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
