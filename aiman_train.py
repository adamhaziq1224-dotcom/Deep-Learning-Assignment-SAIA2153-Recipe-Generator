"""Owner: Aiman. Fine-tune the model. Change ONE thing per experiment.

Baseline:     python aiman_train.py --name baseline
Experiment 1: python aiman_train.py --name shuffle --shuffle
Experiment 2: python aiman_train.py --name low_lr --lr 1e-5
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import BASE_MODEL, MAX_LENGTH, SEED, format_prompt, format_target, set_seed


def load_texts(path, shuffle):
    rng = random.Random(SEED)
    texts = []
    for row in pd.read_csv(path).itertuples():
        names = json.loads(row.ner)
        if shuffle:
            rng.shuffle(names)
        target = format_target(row.title, json.loads(row.ingredients), json.loads(row.directions))
        texts.append(format_prompt(names) + target)
    return texts


def make_loader(texts, tokenizer, batch_size, train):
    def collate(batch):
        enc = tokenizer([t + tokenizer.eos_token for t in batch], truncation=True,
                        max_length=MAX_LENGTH, padding=True, return_tensors="pt")
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        enc["labels"] = labels
        return enc

    return DataLoader(texts, batch_size=batch_size, shuffle=train, collate_fn=collate)


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total = 0.0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.set_grad_enabled(optimizer is not None):
            loss = model(**batch).loss
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total += loss.item()
    return total / len(loader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--shuffle", action="store_true")
    args = parser.parse_args()

    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)

    train_loader = make_loader(load_texts(f"{args.data}/train.csv", args.shuffle),
                               tokenizer, args.batch_size, True)
    val_loader = make_loader(load_texts(f"{args.data}/val.csv", False),
                             tokenizer, args.batch_size, False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    out = Path("models") / args.name
    out.mkdir(parents=True, exist_ok=True)
    history, best = [], float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer)
        val_loss = run_epoch(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(history[-1])
        if val_loss < best:
            best = val_loss
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
        (out / "history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
