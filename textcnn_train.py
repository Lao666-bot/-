# -*- coding: utf-8 -*-
"""
TextCNN 意图分类
================
BERT 太重了，405 条数据喂不饱。
TextCNN 是 NLU 领域经典的轻量方案，小数据上比 BERT 强很多。

结构: Embedding → Conv1d (多尺度) → MaxPool → FC
参数量: ~50K (vs BERT 110M)
速度: <5ms (vs BERT ~50ms)
"""

import os
import json
import time
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "bert_nlu_data")
MODEL_DIR = os.path.join(BASE_DIR, "textcnn_model")

EPOCHS = 50
BATCH_SIZE = 32
LR = 1e-3
EMBED_DIM = 128
FILTER_SIZES = [2, 3, 4, 5]
NUM_FILTERS = 64
MAX_LEN = 32
SEED = 42
DROPOUT = 0.3


def set_seed(seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CharVocab:
    """字符级词表"""
    def __init__(self):
        self.char2id = {"<PAD>": 0, "<UNK>": 1}
        self.id2char = {0: "<PAD>", 1: "<UNK>"}
        self.vocab_size = 2

    def build(self, texts):
        for text in texts:
            for ch in text:
                if ch not in self.char2id:
                    self.char2id[ch] = self.vocab_size
                    self.id2char[self.vocab_size] = ch
                    self.vocab_size += 1
        return self

    def encode(self, text, max_len=MAX_LEN):
        ids = [self.char2id.get(ch, 1) for ch in text[:max_len]]
        ids += [0] * (max_len - len(ids))
        return ids


class IntentDataset(Dataset):
    def __init__(self, data, vocab):
        self.texts = [vocab.encode(d[0]) for d in data]
        self.labels = [d[1] for d in data]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.texts[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class TextCNN(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim=EMBED_DIM,
                 filter_sizes=FILTER_SIZES, num_filters=NUM_FILTERS, dropout=DROPOUT):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, fs) for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)

    def forward(self, x):
        # x: [batch, seq_len]
        emb = self.embedding(x)  # [batch, seq_len, embed_dim]
        emb = emb.permute(0, 2, 1)  # [batch, embed_dim, seq_len]

        conv_outs = [F.relu(conv(emb)) for conv in self.convs]  # each [batch, num_filters, *]
        pooled = [F.max_pool1d(c, c.size(2)).squeeze(2) for c in conv_outs]  # each [batch, num_filters]
        cat = torch.cat(pooled, dim=1)  # [batch, num_filters * len(filter_sizes)]

        out = self.dropout(cat)
        return self.fc(out)


def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[设备] {device}")

    # 加载数据
    with open(os.path.join(DATA_DIR, "intent_train.json"), "r", encoding="utf-8") as f:
        intent_data = json.load(f)
    with open(os.path.join(DATA_DIR, "labels.json"), "r", encoding="utf-8") as f:
        labels = json.load(f)

    num_classes = len(labels["intent_labels"])
    id2intent = {v: k for k, v in labels["intent2id"].items()}
    print(f"[数据] {len(intent_data)} 条, {num_classes} 类")

    # 构建词表
    vocab = CharVocab().build([d[0] for d in intent_data])
    print(f"[词表] {vocab.vocab_size} 字符")

    # 分割 90/10
    indices = list(range(len(intent_data)))
    random.shuffle(indices)
    split = int(len(indices) * 0.9)
    train_data = [intent_data[i] for i in indices[:split]]
    val_data = [intent_data[i] for i in indices[split:]]

    # 数据增强：少样本类 x3
    label_counts = Counter([uid for _, uid in train_data])
    augmented = list(train_data)
    for text, uid in train_data:
        if label_counts[uid] < 5 and uid != labels["intent2id"]["null"]:
            augmented.extend([(text, uid)] * 4)  # 复制 4 次
        elif label_counts[uid] < 10 and uid != labels["intent2id"]["null"]:
            augmented.extend([(text, uid)] * 2)

    print(f"[增强后] {len(augmented)} 条")

    train_ds = IntentDataset(augmented, vocab)
    val_ds = IntentDataset(val_data, vocab)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    model = TextCNN(vocab.vocab_size, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[模型] TextCNN, {total_params/1000:.1f}K 参数")

    best_acc = 0
    t0 = time.time()

    print(f"\n{'='*60}")
    print(f"  训练: {EPOCHS} epochs, batch={BATCH_SIZE}, lr={LR}")
    print(f"{'='*60}\n")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for text_ids, lbls in train_loader:
            text_ids, lbls = text_ids.to(device), lbls.to(device)
            logits = model(text_ids)
            loss = criterion(logits, lbls)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (logits.argmax(-1) == lbls).sum().item()
            total += lbls.size(0)

        scheduler.step()
        train_acc = correct / total * 100

        # Validate
        model.eval()
        v_correct, v_total = 0, 0
        with torch.no_grad():
            for text_ids, lbls in val_loader:
                text_ids, lbls = text_ids.to(device), lbls.to(device)
                logits = model(text_ids)
                v_correct += (logits.argmax(-1) == lbls).sum().item()
                v_total += lbls.size(0)

        val_acc = v_correct / v_total * 100
        marker = ""
        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs(MODEL_DIR, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "pytorch_model.bin"))
            # 保存词表和标签
            with open(os.path.join(MODEL_DIR, "vocab.json"), "w", encoding="utf-8") as f:
                json.dump(vocab.char2id, f, ensure_ascii=False)
            with open(os.path.join(MODEL_DIR, "labels.json"), "w", encoding="utf-8") as f:
                json.dump(labels, f, ensure_ascii=False, indent=2)
            marker = " *"

        if (epoch + 1) % 5 == 0 or marker:
            print(f"  E{epoch+1:3d} | loss={total_loss/len(train_loader):.3f} "
                  f"train={train_acc:.0f}% | val={val_acc:.0f}%{marker}")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  最佳验证准确率: {best_acc:.1f}%")
    print(f"  耗时: {elapsed:.1f}s")
    print(f"  模型: {MODEL_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
