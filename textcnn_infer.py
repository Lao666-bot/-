# -*- coding: utf-8 -*-
"""
TextCNN 推理 + Benchmark 对比
"""
import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "textcnn_model")

# ── TextCNN 模型（与训练一致）──
class TextCNN(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim=128, filter_sizes=[2,3,4,5], num_filters=64, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, num_filters, fs) for fs in filter_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)

    def forward(self, x):
        emb = self.embedding(x).permute(0, 2, 1)
        conv_outs = [F.relu(conv(emb)) for conv in self.convs]
        pooled = [F.max_pool1d(c, c.size(2)).squeeze(2) for c in conv_outs]
        cat = torch.cat(pooled, dim=1)
        return self.fc(self.dropout(cat))


class TextCNNInference:
    def __init__(self, model_dir=None):
        model_dir = model_dir or MODEL_DIR
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with open(os.path.join(model_dir, "vocab.json"), "r", encoding="utf-8") as f:
            self.char2id = json.load(f)
        with open(os.path.join(model_dir, "labels.json"), "r", encoding="utf-8") as f:
            labels = json.load(f)
        self.id2intent = {v: k for k, v in labels["intent2id"].items()}
        num_classes = len(self.id2intent)

        self.model = TextCNN(len(self.char2id), num_classes)
        self.model.load_state_dict(torch.load(os.path.join(model_dir, "pytorch_model.bin"),
                                              map_location=self.device, weights_only=True))
        self.model.to(self.device)
        self.model.eval()
        print(f"[TextCNN] 加载完成 (device={self.device}, classes={num_classes})")

    def encode(self, text, max_len=32):
        ids = [self.char2id.get(ch, 1) for ch in text[:max_len]]
        ids += [0] * (max_len - len(ids))
        return ids

    def predict(self, text):
        """返回 {"event": "xxx", "confidence": 0.95} 或 {"event": null, "confidence": 0.95}"""
        ids = torch.tensor([self.encode(text)], dtype=torch.long).to(self.device)
        with torch.no_grad():
            logits = self.model(ids)
            probs = torch.softmax(logits, dim=-1)
            confidence, intent_id = probs.max(dim=-1)
            confidence = confidence.item()
        intent = self.id2intent.get(intent_id.item(), "null")
        if intent == "null":
            return {"event": None, "confidence": confidence}
        return {"event": intent, "confidence": confidence}

    def predict_with_details(self, text, top_k=3):
        """返回详细信息：top-k 意图 + 置信度，用于路由决策"""
        ids = torch.tensor([self.encode(text)], dtype=torch.long).to(self.device)
        with torch.no_grad():
            logits = self.model(ids)
            probs = torch.softmax(logits, dim=-1)
        topk_probs, topk_ids = probs.topk(top_k, dim=-1)
        results = []
        for prob, idx in zip(topk_probs[0], topk_ids[0]):
            intent = self.id2intent.get(idx.item(), "null")
            results.append({"event": intent, "confidence": prob.item()})
        return results


if __name__ == "__main__":
    nlu = TextCNNInference()

    # 快速测试
    tests = [
        "把客厅灯打开", "空调调到24度", "播放音乐", "晚安",
        "今天天气怎么样", "灯调成蓝色", "风扇开最大", "书房空调除湿",
        "有点冷", "太热了", "讲个笑话", "打开窗户",
    ]
    print(f"\n{'输入':<20} {'事件'}")
    print("-" * 50)
    for t in tests:
        r = nlu.predict(t)
        print(f"{t:<20} {r['event']}")
