"""Owner: Qhairy. Compare the three runs, then test the chosen model once.

Compare on validation data:  python qhairy_evaluate.py --split val --runs baseline shuffle low_lr
Final test of the winner:    python qhairy_evaluate.py --split test --runs <winner>
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from rouge_score import rouge_scorer

from common import format_target, set_seed
from zaed_generate import InputError, RecipeModel, coverage


def evaluate(run, rows):
    set_seed()
    model = RecipeModel(f"models/{run}")
    scorer = rouge_scorer.RougeScorer(["rougeL"])
    results = []
    for row in rows.itertuples():
        try:
            recipe, items = model.generate_recipe(", ".join(json.loads(row.ner)))
        except InputError:
            continue  # names with digits or symbols are outside what the app accepts
        reference = format_target(row.title, json.loads(row.ingredients),
                                  json.loads(row.directions))
        used, _ = coverage(recipe, items)
        results.append({"rougeL": scorer.score(reference, recipe)["rougeL"].fmeasure,
                        "coverage": len(used) / len(items),
                        "input": ", ".join(items), "output": recipe})
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    rows = pd.read_csv(f"data/{args.split}.csv").head(args.limit)
    out = Path("results")
    out.mkdir(exist_ok=True)
    summary = []
    for run in args.runs:
        frame = evaluate(run, rows)
        if frame.empty:
            raise SystemExit("No usable rows to evaluate.")
        frame.sort_values("coverage").to_csv(out / f"{run}_{args.split}_outputs.csv", index=False)
        summary.append({"run": run, "n": len(frame), "rougeL": frame["rougeL"].mean(),
                        "coverage": frame["coverage"].mean()})

        history = pd.DataFrame(json.loads(Path(f"models/{run}/history.json").read_text()))
        history.plot(x="epoch", y=["train_loss", "val_loss"], marker="o", title=run)
        plt.ylabel("loss")
        plt.savefig(out / f"{run}_learning_curve.png", dpi=150, bbox_inches="tight")
        plt.close()

    table = pd.DataFrame(summary)
    table.to_csv(out / f"summary_{args.split}.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
