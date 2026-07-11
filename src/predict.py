"""推理脚本：单条、批量文件、交互式。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from transformers import BertTokenizerFast

from .data_utils import LABEL_NAMES
from .model import build_model


def load_model(checkpoint: str, device: torch.device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    pretrained = ckpt.get("pretrained", "bert-base-chinese")
    max_len = ckpt.get("max_len", 128)
    tokenizer = BertTokenizerFast.from_pretrained(pretrained)
    model = build_model(pretrained).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tokenizer, max_len


@torch.no_grad()
def predict_texts(model, tokenizer, texts: list[str], max_len: int,
                  device: torch.device, batch_size: int = 32) -> list[dict]:
    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(batch, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
        out = model(input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device),
                    token_type_ids=enc["token_type_ids"].to(device))
        probs = torch.softmax(out.logits, dim=-1).cpu().numpy()
        preds = probs.argmax(-1)
        for text, p, pred in zip(batch, probs, preds):
            results.append({
                "text": text,
                "label": LABEL_NAMES[int(pred)],
                "label_id": int(pred),
                "probs": {LABEL_NAMES[k]: float(p[k]) for k in range(len(LABEL_NAMES))},
            })
    return results


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, max_len = load_model(args.checkpoint, device)

    if args.text:
        for r in predict_texts(model, tokenizer, [args.text], max_len, device):
            print(json.dumps(r, ensure_ascii=False, indent=2))
        return

    if args.input:
        in_path = Path(args.input)
        texts = [ln.strip() for ln in in_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        results = predict_texts(model, tokenizer, texts, max_len, device, args.batch_size)

        if args.output:
            out_path = Path(args.output)
            with out_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["text", "label", "prob_negative", "prob_neutral", "prob_positive"])
                for r in results:
                    writer.writerow([r["text"], r["label"],
                                     f"{r['probs']['差评']:.4f}",
                                     f"{r['probs']['中评']:.4f}",
                                     f"{r['probs']['好评']:.4f}"])
            print(f"wrote {len(results)} rows -> {out_path}")
        else:
            for r in results:
                print(f"[{r['label']}] {r['text']}")
        return

    # interactive
    print("interactive mode, type 'quit' / 'exit' to leave.")
    while True:
        try:
            s = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not s or s.lower() in {"quit", "exit"}:
            break
        r = predict_texts(model, tokenizer, [s], max_len, device)[0]
        probs_str = "  ".join(f"{n}:{r['probs'][n]:.3f}" for n in LABEL_NAMES)
        print(f"  -> {r['label']}   {probs_str}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="电影评论情感推理")
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--text", default=None, help="单条文本")
    p.add_argument("--input", default=None, help="输入 txt，每行一条")
    p.add_argument("--output", default=None, help="输出 CSV 路径（仅 --input 模式）")
    p.add_argument("--batch_size", type=int, default=32)
    main(p.parse_args())
