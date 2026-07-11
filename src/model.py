"""BERT 三分类模型：直接复用 BertForSequenceClassification。"""
from __future__ import annotations

import torch
from transformers import BertForSequenceClassification, BertConfig

NUM_LABELS = 3


def build_model(pretrained_name: str = "bert-base-chinese",
                num_labels: int = NUM_LABELS,
                dropout: float | None = None) -> BertForSequenceClassification:
    config = BertConfig.from_pretrained(pretrained_name)
    config.num_labels = num_labels
    if dropout is not None:
        config.hidden_dropout_prob = dropout
    return BertForSequenceClassification.from_pretrained(pretrained_name, config=config)


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
