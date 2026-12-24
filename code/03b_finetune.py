# -*- coding: utf-8 -*-
"""Step 3B: DistilRoBERTa 句对微调（基础版 & 类别加权+长文本改进版）"""
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from common import (BASE, ID2LABEL, LABEL2ID, LABELS, evaluate, load_processed,
                    plot_confusion, save_results)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

train = load_processed("qevasion_train.csv")
test = load_processed("qevasion_test.csv")
y_test = test["label"].map(LABEL2ID).values
groups = train["url"].fillna("na").astype(str).values

timings = {}
tok_path = os.path.join(BASE, "results", "timings_pretrained.json")
if os.path.exists(tok_path):
    timings = json.load(open(tok_path, encoding="utf-8"))


class PairDataset(Dataset):
    def __init__(self, questions, answers, labels):
        self.q = list(questions)
        self.a = list(answers)
        self.y = None if labels is None else list(labels)

    def __len__(self):
        return len(self.q)

    def __getitem__(self, i):
        item = {"q": str(self.q[i]), "a": str(self.a[i])}
        if self.y is not None:
            item["y"] = int(self.y[i])
        return item


def collate(batch, tokenizer=None, max_len=256):
    qs = [b["q"] for b in batch]
    ans = [b["a"] for b in batch]
    enc = tokenizer(qs, ans, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    if "y" in batch[0]:
        enc["labels"] = torch.tensor([b["y"] for b in batch], dtype=torch.long)
    return enc


def run_finetune(name, max_len=256, epochs=3, class_weight=False, lr=2e-5, batch_size=16):
    t_start = time.time()
    tokenizer = AutoTokenizer.from_pretrained("distilroberta-base")
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilroberta-base", num_labels=3).to(DEVICE)

    # 按 url 分组划分 10% 验证集（避免同一访谈泄漏）
    rng = np.random.RandomState(SEED)
    uniq_urls = list(pd.Series(groups).drop_duplicates().values)
    rng.shuffle(uniq_urls)
    val_urls = set(uniq_urls[:max(1, int(len(uniq_urls) * 0.1))])
    val_mask = np.array([g in val_urls for g in groups])
    tr_df = train[~val_mask].reset_index(drop=True)
    va_df = train[val_mask].reset_index(drop=True)
    y_tr_fit = tr_df["label"].map(LABEL2ID).values
    y_va_fit = va_df["label"].map(LABEL2ID).values
    print(f"[{name}] train={len(tr_df)} val={len(va_df)} max_len={max_len} epochs={epochs} cw={class_weight}", flush=True)

    tr_loader = DataLoader(PairDataset(tr_df["question"], tr_df["interview_answer"], y_tr_fit),
                           batch_size=batch_size, shuffle=True,
                           collate_fn=lambda b: collate(b, tokenizer, max_len))
    va_loader = DataLoader(PairDataset(va_df["question"], va_df["interview_answer"], y_va_fit),
                           batch_size=32, shuffle=False,
                           collate_fn=lambda b: collate(b, tokenizer, max_len))

    cw_tensor = None
    if class_weight:
        counts = np.bincount(y_tr_fit, minlength=3)
        w = len(y_tr_fit) / (3.0 * counts)
        cw_tensor = torch.tensor(w, dtype=torch.float).to(DEVICE)
        print("class weights:", w.round(3).tolist(), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(tr_loader) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * 0.1), total_steps)

    best_state, best_f1 = None, -1
    log = []
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for batch in tr_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            labels = batch.pop("labels")
            logits = model(**batch).logits
            if cw_tensor is not None:
                loss = nn.functional.cross_entropy(logits, labels, weight=cw_tensor)
            else:
                loss = nn.functional.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += loss.item()
        avg_loss = tot_loss / max(1, len(tr_loader))

        model.eval()
        preds, golds = [], []
        with torch.no_grad():
            for batch in va_loader:
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                labels = batch.pop("labels")
                logits = model(**batch).logits
                preds.extend(logits.argmax(1).cpu().numpy().tolist())
                golds.extend(labels.cpu().numpy().tolist())
        va_metrics = evaluate(golds, preds, LABELS)
        ep_log = {"epoch": ep, "train_loss": round(avg_loss, 4),
                  "val_acc": va_metrics["accuracy"], "val_macro_f1": va_metrics["macro_f1"]}
        if va_metrics["macro_f1"] > best_f1:
            best_f1 = va_metrics["macro_f1"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        log.append(ep_log)
        print(ep_log, flush=True)

    model.load_state_dict(best_state)
    print(f"[{name}] loaded best val macro-F1={best_f1:.4f}", flush=True)

    # 测试集评估
    te_loader = DataLoader(PairDataset(test["question"], test["interview_answer"], None),
                           batch_size=32, shuffle=False,
                           collate_fn=lambda b: collate(b, tokenizer, max_len))
    model.eval()
    all_logits = []
    with torch.no_grad():
        for batch in te_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            all_logits.append(model(**batch).logits.cpu())
    logits = torch.cat(all_logits, dim=0).numpy()
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs = probs / probs.sum(1, keepdims=True)
    pred = probs.argmax(1)
    m = evaluate(y_test, pred, LABELS)
    pred_df = pd.DataFrame({
        "id": test["index"], "question": test["question"], "answer": test["interview_answer"],
        "gold": test["label"], "pred": [ID2LABEL[p] for p in pred],
        "prob_Clear Reply": probs[:, 0].round(4),
        "prob_Ambivalent Reply": probs[:, 1].round(4),
        "prob_Clear Non-Reply": probs[:, 2].round(4),
    })
    save_results(name, m, pred_df)
    plot_confusion(m, name)
    timings[name] = {"sec": round(time.time() - t_start, 1),
                     "max_len": max_len, "epochs": epochs,
                     "class_weight": class_weight, "lr": lr, "batch_size": batch_size,
                     "best_val_macro_f1": round(best_f1, 4),
                     "n_train": int(len(tr_df)), "n_val": int(len(va_df)),
                     "log": log}
    print(f"[{name}] test: acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f} time={timings[name]['sec']}s", flush=True)
    return m


m_base = run_finetune("pretrained_roberta_ft", max_len=256, epochs=4, class_weight=False, lr=2e-5)
m_imp = run_finetune("pretrained_roberta_ft_improved", max_len=384, epochs=5, class_weight=True, lr=2e-5)

with open(tok_path, "w", encoding="utf-8") as f:
    json.dump(timings, f, ensure_ascii=False, indent=2)
print("done", flush=True)
