from __future__ import annotations

import argparse
import random

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from python.lora_torch import inject_lora


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune BERT-style model with LoRA (no PEFT dependency).")
    p.add_argument("--model-name", type=str, default="bert-base-uncased")
    p.add_argument("--dataset-name", type=str, default="glue")
    p.add_argument("--dataset-config", type=str, default="sst2")
    p.add_argument("--text-key", type=str, default="sentence")
    p.add_argument("--label-key", type=str, default="label")
    p.add_argument("--output-dir", type=str, default="outputs")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-train-samples", type=int, default=2000)
    p.add_argument("--max-eval-samples", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--target-modules", type=str, default="query,value")
    p.add_argument("--use-c-in-eval", action="store_true")
    p.add_argument("--c-lib-path", type=str, default=None)
    return p.parse_args()


def collate_fn_builder(tokenizer, text_key: str, label_key: str, max_length: int):
    def collate_fn(batch):
        texts = [item[text_key] for item in batch]
        labels = torch.tensor([item[label_key] for item in batch], dtype=torch.long)
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = labels
        return enc

    return collate_fn


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        loss = out.loss
        logits = out.logits
        total_loss += loss.item() * logits.size(0)
        preds = logits.argmax(dim=-1)
        correct += (preds == batch["labels"]).sum().item()
        total += logits.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = load_dataset(args.dataset_name, args.dataset_config)
    train_ds = ds["train"]
    val_split = "validation" if "validation" in ds else "test"
    eval_ds = ds[val_split]

    if args.max_train_samples > 0:
        train_ds = train_ds.select(range(min(args.max_train_samples, len(train_ds))))
    if args.max_eval_samples > 0:
        eval_ds = eval_ds.select(range(min(args.max_eval_samples, len(eval_ds))))

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    num_labels = len(set(train_ds[args.label_key]))
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=num_labels)

    target_modules = tuple(x.strip().lower() for x in args.target_modules.split(",") if x.strip())
    replaced = inject_lora(
        model,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        target_modules=target_modules,
        use_c_in_eval=args.use_c_in_eval,
        c_lib_path=args.c_lib_path,
    )
    if replaced == 0:
        raise RuntimeError(f"No target linear modules matched tokens: {target_modules}")

    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    collate_fn = collate_fn_builder(tokenizer, args.text_key, args.label_key, args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    print(f"Using device={device}, lora_layers={replaced}, trainable_params={sum(p.numel() for p in trainable)}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            bsz = batch["labels"].size(0)
            running_loss += loss.item() * bsz
            seen += bsz
            pbar.set_postfix(loss=running_loss / max(seen, 1))

        val_loss, val_acc = evaluate(model, eval_loader, device)
        print(f"Epoch {epoch}: eval_loss={val_loss:.4f}, eval_acc={val_acc:.4f}")

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved model+tokenizer to {args.output_dir}")


if __name__ == "__main__":
    main()
