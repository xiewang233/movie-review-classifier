"""数据准备：把原始 CSV/TSV 切分成 train/dev/test 三份，标签统一成 0/1/2。

支持两种输入格式（自动嗅探）：
  1) 两列 CSV: text,label   其中 label 可以是 0/1/2、差评/中评/好评、negative/neutral/positive、星级 1-5
  2) DMSC 豆瓣电影短评格式: 列含 'Comment'/'Comments'/'comment' 和 'Star'/'star'/'Rating'

用法示例:
    python prepare_data.py --input raw.csv --out_dir data --split 0.8 0.1 0.1 --seed 42
    python prepare_data.py --input dmsc.csv --out_dir data --has_star --per_class 5000
"""
from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

import pandas as pd

from src.data_utils import parse_label


def _find_col(cols: list[str], candidates: list[str]) -> int | None:
    for cand in candidates:
        for i, c in enumerate(cols):
            if c.strip().lower() == cand.lower():
                return i
    # 模糊匹配
    for cand in candidates:
        for i, c in enumerate(cols):
            if cand.lower() in c.strip().lower():
                return i
    return None


def load_raw(path: Path, has_star: bool | None) -> tuple[list[str], list[str]]:
    """返回 (texts, raw_labels)，has_star=None 自动嗅探。"""
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
        cols = list(df.columns)
        text_idx = _find_col(cols, ["Comment", "Comments", "comment", "text", "Text", "review", "content", "内容", "评论"])
        label_idx = _find_col(cols, ["Star", "star", "Rating", "rating", "label", "Label", "score", "星级", "评分"])
        texts = df.iloc[:, text_idx].astype(str).tolist()
        labels = df.iloc[:, label_idx].astype(str).tolist()
        return texts, labels

    # 文本：先用 pandas 试探分隔符
    try:
        df = pd.read_csv(path, encoding="utf-8", sep=None, engine="python", nrows=5)
        delim = str(df.columns).count(",") > 0 and "," or (str(df.columns).count("\t") > 0 and "\t" or ",")
    except Exception:
        delim = ","

    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter=delim)
        rows = list(reader)
    if not rows:
        return [], []

    header = rows[0]
    text_idx = _find_col(header, ["Comment", "Comments", "comment", "text", "Text", "review", "content", "内容", "评论"])
    label_idx = _find_col(header, ["Star", "star", "Rating", "rating", "label", "Label", "score", "星级", "评分"])

    if text_idx is None or label_idx is None:
        # 退化：默认第 0 列文本、第 1 列标签
        text_idx = text_idx or 0
        label_idx = label_idx or 1
        data_rows = rows
    else:
        data_rows = rows[1:]

    texts, labels = [], []
    for row in data_rows:
        if len(row) <= max(text_idx, label_idx):
            continue
        t = row[text_idx].strip()
        l = row[label_idx].strip()
        if t and l:
            texts.append(t)
            labels.append(l)
    return texts, labels


def to_examples(texts: list[str], raw_labels: list[str]) -> list[tuple[str, int]]:
    out = []
    for t, r in zip(texts, raw_labels):
        lbl = parse_label(r)
        if lbl is not None and t:
            out.append((t, lbl))
    return out


def balance_per_class(examples: list[tuple[str, int]], per_class: int | None,
                      seed: int) -> list[tuple[str, int]]:
    if per_class is None:
        return examples
    rng = random.Random(seed)
    by_class: dict[int, list[tuple[str, int]]] = {0: [], 1: [], 2: []}
    for ex in examples:
        by_class[ex[1]].append(ex)
    out: list[tuple[str, int]] = []
    for k in (0, 1, 2):
        rng.shuffle(by_class[k])
        out.extend(by_class[k][:per_class])
    rng.shuffle(out)
    return out


def split_and_write(examples: list[tuple[str, int]], out_dir: Path,
                    split: tuple[float, float, float], seed: int) -> None:
    rng = random.Random(seed)
    rng.shuffle(examples)
    n = len(examples)
    n_train = int(n * split[0])
    n_dev = int(n * split[1])
    train = examples[:n_train]
    dev = examples[n_train:n_train + n_dev]
    test = examples[n_train + n_dev:]

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in (("train", train), ("dev", dev), ("test", test)):
        path = out_dir / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["text", "label"])
            w.writerows(subset)
        counts = {0: 0, 1: 0, 2: 0}
        for _, y in subset:
            counts[y] += 1
        print(f"{name}: {len(subset)} rows -> 差评:{counts[0]} 中评:{counts[1]} 好评:{counts[2]}  ({path})")


def main(args: argparse.Namespace) -> None:
    texts, raw_labels = load_raw(Path(args.input), args.has_star)
    print(f"loaded {len(texts)} raw rows from {args.input}")
    examples = to_examples(texts, raw_labels)
    print(f"parsed {len(examples)} valid examples")
    examples = balance_per_class(examples, args.per_class, args.seed)
    print(f"after balance: {len(examples)} examples")
    split_and_write(examples, Path(args.out_dir), tuple(args.split), args.seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="准备数据：CSV/TSV -> train/dev/test.csv")
    p.add_argument("--input", required=True, help="原始 CSV/TSV/Excel")
    p.add_argument("--out_dir", default="data")
    p.add_argument("--split", nargs=3, type=float, default=[0.8, 0.1, 0.1],
                   metavar=("TRAIN", "DEV", "TEST"))
    p.add_argument("--per_class", type=int, default=None,
                   help="每个类别的最大样本数（平衡采样），不设则全部使用")
    p.add_argument("--has_star", action="store_true", default=None,
                   help="提示 label 是星级（脚本一般会自动嗅探）")
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
