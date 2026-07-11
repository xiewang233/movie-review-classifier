"""数据加载与预处理：BERT tokenizer + Dataset/DataLoader。"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizerFast

LABEL_NAMES = ["差评", "中评", "好评"]
LABEL_TO_ID = {"差评": 0, "中评": 1, "好评": 2,
               "negative": 0, "neutral": 1, "positive": 2,
               "neg": 0, "neu": 1, "pos": 2}


@dataclass
class Example:
    text: str
    label: int


def parse_label(raw: str) -> int | None:
    raw = raw.strip()
    if raw in {"0", "1", "2"}:
        return int(raw)
    key = raw.lower()
    if key in LABEL_TO_ID:
        return LABEL_TO_ID[key]
    try:
        star = float(raw)
    except ValueError:
        return None
    if star <= 2:
        return 0
    if star == 3:
        return 1
    return 2


def read_csv_examples(path: str | Path, text_col: int = 0, label_col: int = 1,
                      has_header: bool = True, delimiter: str = ",") -> list[Example]:
    """通用 CSV 读取。label 支持 0/1/2、差评/中评/好评、negative/neutral/positive、星级数字。"""
    examples: list[Example] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter=delimiter)
        for i, row in enumerate(reader):
            if has_header and i == 0:
                continue
            if len(row) <= max(text_col, label_col):
                continue
            text = row[text_col].strip()
            raw = row[label_col].strip()
            if not text or not raw:
                continue
            label = parse_label(raw)
            if label is None:
                continue
            examples.append(Example(text=text, label=label))
    return examples


class ReviewDataset(Dataset):
    def __init__(self, examples: Iterable[Example], tokenizer: BertTokenizerFast, max_len: int = 128):
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        enc = self.tokenizer(
            ex.text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "token_type_ids": enc["token_type_ids"].squeeze(0),
            "label": torch.tensor(ex.label, dtype=torch.long),
        }


def make_loader(examples: Iterable[Example], tokenizer: BertTokenizerFast,
                batch_size: int, max_len: int, shuffle: bool,
                num_workers: int = 0) -> DataLoader:
    return DataLoader(ReviewDataset(examples, tokenizer, max_len),
                      batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def build_dataloaders(train_path: str, dev_path: str, test_path: str | None,
                      tokenizer: BertTokenizerFast, batch_size: int = 32,
                      max_len: int = 128, num_workers: int = 0
                      ) -> dict[str, DataLoader | None]:
    return {
        "train": make_loader(read_csv_examples(train_path), tokenizer, batch_size, max_len, True, num_workers),
        "dev":   make_loader(read_csv_examples(dev_path),   tokenizer, batch_size, max_len, False, num_workers),
        "test":  make_loader(read_csv_examples(test_path),  tokenizer, batch_size, max_len, False, num_workers)
                 if test_path else None,
    }
