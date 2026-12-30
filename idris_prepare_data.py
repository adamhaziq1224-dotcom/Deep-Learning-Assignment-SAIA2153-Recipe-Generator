"""Owner: Idris. Clean, explore and split RecipeNLG.

Run: python idris_prepare_data.py --csv path/to/recipes.csv --sample 20000
(Download the CSV from Kaggle first: paultimothymooney/recipenlg)
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import SEED


def parse_list(text):
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return []
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()]


def split_of(title):
    """Same title always lands in the same split, which limits leakage."""
    bucket = int(hashlib.md5(title.lower().encode()).hexdigest(), 16) % 10
    return "test" if bucket == 0 else "val" if bucket == 1 else "train"


def load_sample(path, sample):
    """Random sample read in chunks, so the 2 GB file fits in memory."""
    rng = np.random.default_rng(SEED)
    pool = None
    for chunk in pd.read_csv(path, chunksize=100_000):
        chunk.columns = [c.lower() for c in chunk.columns]
        chunk = chunk[["title", "ingredients", "directions", "ner"]]
        chunk = chunk.assign(key=rng.random(len(chunk)))
        pool = pd.concat([pool, chunk]).nsmallest(sample * 2, "key")
    return pool.drop(columns="key")


def clean(df, sample):
    df = df.dropna().copy()
    for col in ["ingredients", "directions", "ner"]:
        df[col] = df[col].map(parse_list)
    df = df[df["ner"].map(lambda x: 2 <= len(x) <= 15)]
    df = df[df["directions"].map(len) > 0]
    df["title"] = df["title"].str.strip()
    key = df["title"].str.lower() + "|" + df["ner"].map(lambda x: ",".join(sorted(x)).lower())
    df = df[~key.duplicated()]
    return df.sample(min(sample, len(df)), random_state=SEED)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--sample", type=int, default=20000)
    parser.add_argument("--out", default="data")
    args = parser.parse_args()

    df = clean(load_sample(args.csv, args.sample), args.sample)
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    # Exploratory figures for the report
    stats = pd.DataFrame({
        "ingredients_per_recipe": df["ner"].map(len),
        "steps_per_recipe": df["directions"].map(len),
    }).describe()
    stats.to_csv(out / "eda_summary.csv")
    pd.Series([i.lower() for row in df["ner"] for i in row]).value_counts().head(20).to_csv(
        out / "top_ingredients.csv")
    print(stats)

    df["split"] = df["title"].map(split_of)
    for name in ["train", "val", "test"]:
        part = df[df["split"] == name].drop(columns="split").copy()
        for col in ["ingredients", "directions", "ner"]:
            part[col] = part[col].map(json.dumps)
        part.to_csv(out / f"{name}.csv", index=False)
        print(name, len(part))


if __name__ == "__main__":
    main()
