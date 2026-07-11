"""训练入口：python -m src.train --train data/train.csv --dev data/dev.csv"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup

from .data_utils import LABEL_NAMES, build_dataloaders
from .model import build_model, count_parameters


def setup_logging(log_dir: str) -> Path:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(log_dir) / f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)
    logging.info(f"log file -> {log_path}")
    return log_path


def ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    losses, correct, total = [], 0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        token_type_ids=batch["token_type_ids"],
                        labels=batch["label"])
            losses.append(out.loss.item())
            pred = out.logits.argmax(-1)
            correct += (pred == batch["label"]).sum().item()
            total += batch["label"].size(0)
    return float(np.mean(losses)), correct / max(total, 1)


def train(args: argparse.Namespace) -> None:
    setup_logging(args.log_dir)
    train_start = time.time()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"[device] {device}  cuda={torch.cuda.is_available()}")
    if device.type == "cuda":
        logging.info(f"[gpu] {torch.cuda.get_device_name(0)}")

    tokenizer = BertTokenizerFast.from_pretrained(args.pretrained)
    loaders = build_dataloaders(args.train, args.dev, args.test, tokenizer,
                                batch_size=args.batch_size, max_len=args.max_len,
                                num_workers=args.num_workers)
    n_train_batches = len(loaders["train"])
    logging.info(f"[data] train={n_train_batches*args.batch_size} batches={n_train_batches} "
                 f"dev={len(loaders['dev'])*args.batch_size} "
                 f"test={len(loaders['test'])*args.batch_size if loaders['test'] else 0} "
                 f"max_len={args.max_len} bs={args.batch_size}")

    model = build_model(args.pretrained, dropout=args.dropout).to(device)
    total, trainable = count_parameters(model)
    logging.info(f"[model] {args.pretrained}  params total={total/1e6:.1f}M trainable={trainable/1e6:.1f}M")

    optimizer = AdamW([p for p in model.parameters() if p.requires_grad],
                      lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, n_train_batches * args.epochs // args.grad_accum)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best.pt"
    history_path = output_dir / "history.json"
    best_acc, bad_epochs = 0.0, 0
    history: list[dict] = []

    logging.info(f"[config] epochs={args.epochs} lr={args.lr} wd={args.weight_decay} "
                 f"grad_accum={args.grad_accum} patience={args.patience}")
    logging.info(f"[START] training begin at {ts()}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        run_loss = 0.0
        optimizer.zero_grad()
        t0 = time.time()
        last_log = time.time()
        pbar = tqdm(loaders["train"], desc=f"epoch {epoch}/{args.epochs}", mininterval=2.0)
        for step, batch in enumerate(pbar):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        token_type_ids=batch["token_type_ids"],
                        labels=batch["label"])
            loss = out.loss / args.grad_accum
            loss.backward()
            run_loss += out.loss.item()
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            now = time.time()
            if now - last_log >= args.log_every_sec:
                last_log = now
                spd = (step + 1) / (now - t0)
                eta = (n_train_batches - step - 1) / max(spd, 1e-6)
                cur_lr = scheduler.get_last_lr()[0]
                pbar.set_postfix(loss=f"{run_loss/(step+1):.4f}", spd=f"{spd:.2f}it/s")
                logging.info(f"[tick] epoch {epoch}/{args.epochs} "
                             f"step {step+1}/{n_train_batches} ({(step+1)/n_train_batches*100:.1f}%) "
                             f"loss={run_loss/(step+1):.4f} lr={cur_lr:.2e} "
                             f"speed={spd:.2f}it/s eta_epoch={eta:.0f}s")

        dev_loss, dev_acc = evaluate(model, loaders["dev"], device)
        train_loss = run_loss / n_train_batches
        elapsed = time.time() - t0
        total_elapsed = time.time() - train_start
        improved = dev_acc > best_acc

        logging.info(f"[EPOCH {epoch}/{args.epochs}] "
                     f"train_loss={train_loss:.4f} dev_loss={dev_loss:.4f} dev_acc={dev_acc:.4f} "
                     f"{'*BEST*' if improved else f'no_improve({bad_epochs+1}/{args.patience})'} "
                     f"epoch_time={elapsed:.0f}s total={total_elapsed/60:.1f}min")

        history.append({"epoch": epoch, "train_loss": train_loss,
                        "dev_loss": dev_loss, "dev_acc": dev_acc,
                        "epoch_time_sec": elapsed, "best": improved})
        history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

        if improved:
            best_acc = dev_acc
            bad_epochs = 0
            torch.save({"model_state": model.state_dict(),
                        "pretrained": args.pretrained,
                        "max_len": args.max_len,
                        "best_acc": best_acc,
                        "epoch": epoch}, best_path)
            logging.info(f"  -> saved best.pt (acc={best_acc:.4f})")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                logging.info(f"  early stop triggered (patience={args.patience})")
                break

    logging.info(f"[DONE] best dev acc = {best_acc:.4f}  total time={(time.time()-train_start)/60:.1f}min")

    if args.test and (output_dir / "best.pt").exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        test_loss, test_acc = evaluate(model, loaders["test"], device)
        logging.info(f"[TEST] loss={test_loss:.4f} acc={test_acc:.4f}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BERT 三分类训练")
    p.add_argument("--train", required=True)
    p.add_argument("--dev",   required=True)
    p.add_argument("--test",  default=None)
    p.add_argument("--pretrained", default="bert-base-chinese")
    p.add_argument("--output_dir", default="checkpoints")
    p.add_argument("--log_dir", default="logs")
    p.add_argument("--log_every_sec", type=float, default=60.0,
                   help="多少秒打一行进度心跳（默认 60，方便分钟级汇报）")
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    train(build_argparser().parse_args())
