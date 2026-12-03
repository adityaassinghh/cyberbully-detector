"""Fine-tune a multilingual transformer for the 4 classes.

Good starting models (all on the Hugging Face Hub):
    xlm-roberta-base            default, multilingual, no access request needed
    google/muril-base-cased     built for Indian languages incl. Roman-script Hindi (check the model page for access terms)
    ai4bharat/IndicBERTv2-MLM-only

Run:
    python -m src.train_transformer --epochs 3
    python -m src.train_transformer --model google/muril-base-cased --epochs 4 --batch-size 16

CPU training is slow. A free GPU (Google Colab / Kaggle) is the practical option:
upload this folder, `pip install -r requirements-transformer.txt`, run the same command,
then download models/transformer/ back into this project.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np

from .config import REPORTS_DIR, SAMPLE_DATA, TRANSFORMER_DIR, force_utf8_stdout
from .data import add_extra, load_labeled_csv, train_val_test_split
from .labels import LABEL2ID, LABELS
from .metrics import summarize
from .preprocess import normalize


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(SAMPLE_DATA))
    p.add_argument("--extra", default=None, help="moderator feedback CSV added to training only")
    p.add_argument("--model", default="xlm-roberta-base")
    p.add_argument("--out", default=str(TRANSFORMER_DIR))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-len", type=int, default=96)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    force_utf8_stdout()
    args = parse_args()
    try:
        import torch
        from sklearn.metrics import f1_score
        from torch.utils.data import DataLoader
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    except ImportError as exc:
        raise SystemExit(
            "torch / transformers are not installed. Run:  pip install -r requirements-transformer.txt"
        ) from exc

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    df = load_labeled_csv(args.data)
    train, val, test = train_val_test_split(df, seed=args.seed)  # identical split to the baseline
    if args.extra:
        train = add_extra(train, args.extra)

    device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    print(f"device={device}  train={len(train)}  val={len(val)}  test={len(test)}  model={args.model}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(LABELS),
        id2label={i: l for i, l in enumerate(LABELS)},
        label2id=LABEL2ID,
    ).to(device)

    def make_loader(frame, shuffle: bool) -> DataLoader:
        enc = tokenizer([normalize(t) for t in frame["text"]], truncation=True, max_length=args.max_len)
        labels = [LABEL2ID[l] for l in frame["label"]]
        items = [
            ({"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i]}, labels[i])
            for i in range(len(labels))
        ]

        def collate(batch):
            padded = tokenizer.pad([f for f, _ in batch], return_tensors="pt")
            padded["labels"] = torch.tensor([y for _, y in batch])
            return padded

        return DataLoader(items, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate)

    train_loader = make_loader(train, shuffle=True)
    val_loader = make_loader(val, shuffle=False)
    test_loader = make_loader(test, shuffle=False)

    # Class weights: rarer classes count more, so recall on threats is not sacrificed.
    counts = np.bincount([LABEL2ID[l] for l in train["label"]], minlength=len(LABELS)).astype(float)
    weights = counts.sum() / (len(LABELS) * np.maximum(counts, 1.0))
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float, device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    @torch.no_grad()
    def predict_probs(loader: DataLoader) -> np.ndarray:
        model.eval()
        out = []
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            out.append(torch.softmax(model(**inputs).logits, dim=-1).cpu().numpy())
        return np.concatenate(out)

    best_f1, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, running = time.time(), 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            loss = loss_fn(model(**batch).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += loss.item()
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss={running / step:.4f}")

        val_probs = predict_probs(val_loader)
        val_f1 = f1_score(val["label"], [LABELS[i] for i in val_probs.argmax(1)], labels=LABELS, average="macro", zero_division=0)
        print(f"epoch {epoch}/{args.epochs}  train_loss={running / len(train_loader):.4f}  val_macro_f1={val_f1:.4f}  ({time.time() - start:.0f}s)")
        if val_f1 > best_f1:  # pick the epoch on VALIDATION data, never on the test set
            best_f1 = val_f1
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

    model.load_state_dict(best_state)
    summarize("transformer", test, predict_probs(test_loader), REPORTS_DIR)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "labels.json").write_text(json.dumps(LABELS), encoding="utf-8")
    print(f"\nModel saved to {out_dir}. The API/dashboard now use it automatically (CB_BACKEND=baseline to override).")


if __name__ == "__main__":
    main()
