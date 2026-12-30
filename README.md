# ResipiBuddy (G07 starter code)

Starter code. It has not been trained on RecipeNLG yet.

## Setup
    pip install -r requirements.txt

## Data
Run `python idris_download_data.py`, or download the CSV from https://www.kaggle.com/datasets/paultimothymooney/recipenlg
Read the dataset's terms of use first.

## Run, in order
    python idris_prepare_data.py --csv path/to/recipes.csv --sample 500   # quick trial, then 20000
    python aiman_train.py --name baseline
    python aiman_train.py --name shuffle --shuffle
    python aiman_train.py --name low_lr --lr 1e-5
    python qhairy_evaluate.py --split val --runs baseline shuffle low_lr
    python qhairy_evaluate.py --split test --runs <winner>
    python zaed_test_app.py models/<winner>
    python adam_app.py --model models/<winner>

Use a GPU (for example Google Colab) for training.
Before submitting, pin exact versions with `pip freeze` in requirements.txt,
and include the trained model weights or instructions to get them.
