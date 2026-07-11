"""评估脚本：在测试集上输出准确率、classification_report、混淆矩阵。"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BertTokenizerFast

from .data_utils import LABEL_NAMES, ReviewDataset, read_csv_examples
from .model import build_model


@torch.no_grad()
def predict_all(model, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, golds = [], []
    for batch in tqdm(loader, desc="eval"):
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        tt = batch["token_type_ids"].to(device)
        out = model(input_ids=ids, attention_mask=mask, token_type_ids=tt)
        preds.append(out.logits.argmax(-1).cpu().numpy())
        golds.append(batch["label"].numpy())
    return np.concatenate(preds), np.concatenate(golds)


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    pretrained = ckpt.get("pretrained", "bert-base-chinese")
    max_len = ckpt.get("max_len", 128)

    tokenizer = BertTokenizerFast.from_pretrained(pretrained)
    model = build_model(pretrained).to(device)
    model.load_state_dict(ckpt["model_state"])

    examples = read_csv_examples(args.data)
    loader = DataLoader(ReviewDataset(examples, tokenizer, max_len),
                        batch_size=args.batch_size, shuffle=False)
    preds, golds = predict_all(model, loader, device)

    print(f"=== {len(examples)} samples ===")
    print(classification_report(golds, preds, target_names=LABEL_NAMES, digits=4))
    print("Confusion matrix (rows=true, cols=pred):")
    print(f"{'':10}", "  ".join(f"{n:>5}" for n in LABEL_NAMES))
    cm = confusion_matrix(golds, preds)
    for name, row in zip(LABEL_NAMES, cm):
        print(f"{name:10}", "  ".join(f"{v:>5}" for v in row))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="评估")
    p.add_argument("--data", required=True, help="测试/验证 CSV")
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--batch_size", type=int, default=64)
    main(p.parse_args())
