"""生成训练结果可视化截图：训练曲线 + 混淆矩阵 + 数据集分布。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BertTokenizerFast

import sys
sys.path.insert(0, str(Path(__file__).parent))
from src.data_utils import LABEL_NAMES, ReviewDataset, read_csv_examples
from src.model import build_model

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CKPT = "checkpoints/best.pt"
DATA_DIR = Path("data")
ASSETS = Path("assets")
ASSETS.mkdir(exist_ok=True)


# ---- 1) 训练曲线 ----
def plot_training_curves() -> dict | None:
    hist_path = Path("checkpoints/history.json")
    if not hist_path.exists():
        print("history.json not found, skip curves")
        return None
    history = json.loads(hist_path.read_text(encoding="utf-8"))
    if not history:
        return None

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    dev_loss = [h["dev_loss"] for h in history]
    dev_acc = [h["dev_acc"] for h in history]
    best_epoch = max(history, key=lambda h: h["dev_acc"])["epoch"]
    best_acc = max(h["dev_acc"] for h in history)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    ax = axes[0]
    ax.plot(epochs, train_loss, "o-", color="#1f77b4", label="train loss", linewidth=2, markersize=7)
    ax.plot(epochs, dev_loss, "s-", color="#d62728", label="dev loss", linewidth=2, markersize=7)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("训练 Loss 曲线")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax = axes[1]
    ax.plot(epochs, [a * 100 for a in dev_acc], "o-", color="#2ca02c",
            label="dev accuracy", linewidth=2, markersize=8)
    ax.axhline(best_acc * 100, color="orange", linestyle="--", alpha=0.5,
               label=f"best={best_acc*100:.2f}% (epoch {best_epoch})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("验证集准确率")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    out = ASSETS / "training_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {out}")
    return {"best_epoch": best_epoch, "best_acc": best_acc,
            "final_epoch": epochs[-1], "n_epochs": len(epochs)}


# ---- 2) 混淆矩阵 + 分类报告 ----
def plot_confusion_matrix() -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    pretrained = ckpt.get("pretrained", "bert-base-chinese")
    max_len = ckpt.get("max_len", 128)

    tokenizer = BertTokenizerFast.from_pretrained(pretrained)
    model = build_model(pretrained).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    examples = read_csv_examples(DATA_DIR / "test.csv")
    loader = DataLoader(ReviewDataset(examples, tokenizer, max_len),
                        batch_size=64, shuffle=False)

    preds, golds = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="predict"):
            out = model(input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                        token_type_ids=batch["token_type_ids"].to(device))
            preds.append(out.logits.argmax(-1).cpu().numpy())
            golds.append(batch["label"].numpy())
    preds = np.concatenate(preds)
    golds = np.concatenate(golds)

    cm = confusion_matrix(golds, preds, labels=[0, 1, 2])
    report = classification_report(golds, preds, target_names=LABEL_NAMES,
                                   digits=4, output_dict=True)
    text_report = classification_report(golds, preds, target_names=LABEL_NAMES, digits=4)
    print("\n=== test classification report ===")
    print(text_report)

    Path("checkpoints/test_report.txt").write_text(text_report, encoding="utf-8")
    Path("checkpoints/test_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 左：数字混淆矩阵
    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(LABEL_NAMES)
    ax.set_yticklabels(LABEL_NAMES)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    ax.set_title("混淆矩阵 (计数)")
    thresh = cm.max() / 2
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=14)
    plt.colorbar(im, ax=ax, fraction=0.046)

    # 右：归一化混淆矩阵
    ax = axes[1]
    cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(LABEL_NAMES)
    ax.set_yticklabels(LABEL_NAMES)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    ax.set_title("混淆矩阵 (行归一化)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cmn[i, j]*100:.1f}%", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=12)
    plt.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    out = ASSETS / "confusion_matrix.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {out}")
    return {"accuracy": report["accuracy"],
            "macro_f1": report["macro avg"]["f1-score"],
            "per_class": {n: {"precision": report[n]["precision"],
                              "recall": report[n]["recall"],
                              "f1": report[n]["f1-score"],
                              "support": report[n]["support"]} for n in LABEL_NAMES}}


# ---- 3) 数据集分布 ----
def plot_data_distribution() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    colors = ["#d62728", "#ff7f0e", "#2ca02c"]
    for ax, split in zip(axes, ["train", "dev", "test"]):
        path = DATA_DIR / f"{split}.csv"
        examples = read_csv_examples(path)
        counts = [0, 0, 0]
        for ex in examples:
            counts[ex.label] += 1
        bars = ax.bar(LABEL_NAMES, counts, color=colors)
        for b, c in zip(bars, counts):
            ax.text(b.get_x() + b.get_width()/2, b.get_height(),
                    f"{c:,}", ha="center", va="bottom", fontsize=11)
        ax.set_title(f"{split} set  (total {sum(counts):,})")
        ax.set_ylabel("samples")
        ax.set_ylim(0, max(counts) * 1.15)
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    out = ASSETS / "data_distribution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {out}")


if __name__ == "__main__":
    print("--- 1. training curves ---")
    train_info = plot_training_curves()
    print("\n--- 2. confusion matrix ---")
    test_info = plot_confusion_matrix()
    print("\n--- 3. data distribution ---")
    plot_data_distribution()

    summary = {"train": train_info, "test": test_info}
    Path("checkpoints/summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
