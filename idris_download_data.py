"""Owner: Idris. Downloads RecipeNLG from Kaggle (needs: pip install kagglehub)."""
from pathlib import Path

import kagglehub

folder = Path(kagglehub.dataset_download("paultimothymooney/recipenlg"))
for csv in folder.rglob("*.csv"):
    print("Use this path with idris_prepare_data.py --csv:", csv)
