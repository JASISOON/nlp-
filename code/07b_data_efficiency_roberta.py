# -*- coding: utf-8 -*-
"""Step 7B: 数据效率扩展 —— DistilRoBERTa 句对微调在 10% / 30% / 100% QNLI 数据上的对比。

固定配置（跨比例一致）：max_len=128, batch=32, lr=2e-5, epochs=3,
weight_decay=0.01, warmup 10%, seed=42, 不做早停（取第 3 轮结果）。
"""
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from common import BASE, evaluate, load_processed

SEED = 42
FRACTIONS = [0.10, 0.30, 1.00]
BIN_LABELS = ["Clear Reply", "Not Clear Reply"]
RESULTS_DIR = os.path.join(BASE, "results")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def truncate_words(text, max_words=512):
    return " ".join(str(text).replace("[SEP]", " ||| ").split()[:max_words])


def stratified_subsample(y, frac, seed):
    if frac >= 1.0:
        return np.arange(len(y))
    rng = np.random.RandomState(seed)
    idx = []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        n = int(round(len(ci) * frac))
        idx.extend(rng.choice(ci, size=n, replace=False).tolist())
    return np.array(sorted(idx))


class PairDataset(Dataset):
    def __init__(self, questions, answers, labels):
        self.q = list(questions)
        self.a = list(answers)
        self.y = list(labels)

    def __len__(self):
        return len(self.q)

    def __getitem__(self, i):
        return {"q": str(self.q[i]), "a": str(self.a[i]), "y": int(self.y[i])}


def collate(batch, tokenizer, max_len):
    enc = tokenizer([b["q"] for b in batch], [b["a"] for b in batch],
                    truncation=True, max_length=max_len, padding=True,
                    return_tensors="pt")
    enc["labels"] = torch.tensor([b["y"] for b in batch], dtype=torch.long)
    return enc


qtr = load_processed("qnli_train.csv")
qte = load_processed("qnli_test.csv")
y_tr = qtr["label_id"].values.astype(int)
y_te = qte["label_id"].values.astype(int)

tokenizer = AutoTokenizer.from_pretrained("distilroberta-base", local_files_only=True)
te_loader = DataLoader(PairDataset(qte["question"], qte["interview_answer"], y_te),
                       batch_size=64, shuffle=False,
                       collate_fn=lambda b: collate(b, tokenizer, 128))


def predict(model, loader):
    model.eval()
    all_logits = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            batch.pop("labels")
            all_logits.append(model(**batch).logits.cpu())
    logits = torch.cat(all_logits, dim=0).numpy()
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs = probs / probs.sum(1, keepdims=True)
    return probs


runs = []
for frac in FRACTIONS:
    idx = stratified_subsample(y_tr, frac, SEED)
    n_train = len(idx)
    tr_df = qtr.iloc[idx].reset_index(drop=True)
    y_sub = y_tr[idx]
    print(f">>> roberta frac={frac} n_train={n_train}", flush=True)

    t0 = time.time()
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilroberta-base", num_labels=2, local_files_only=True).to(DEVICE)
    train_loader = DataLoader(PairDataset(tr_df["question"], tr_df["interview_answer"], y_sub),
                              batch_size=32, shuffle=True,
                              collate_fn=lambda b: collate(b, tokenizer, 128))
    epochs = 3
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * 0.1), total_steps)

    ep_log = []
    last_probs = None
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            labels = batch.pop("labels")
            logits = model(**batch).logits
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += loss.item()
        probs = predict(model, te_loader)
        m_ep = evaluate(y_te, probs.argmax(1), BIN_LABELS)
        ep_log.append({"epoch": ep, "train_loss": round(tot_loss / len(train_loader), 4),
                       "test_acc": m_ep["accuracy"], "test_macro_f1": m_ep["macro_f1"]})
        print(" ", ep_log[-1], flush=True)
        last_probs = probs

    final_pred = last_probs.argmax(1)
    m_final = evaluate(y_te, final_pred, BIN_LABELS)
    sec = time.time() - t0
    pred_df = pd.DataFrame({
        "id": np.arange(len(y_te)),
        "question": qte["question"], "answer": qte["interview_answer"],
        "gold": [BIN_LABELS[i] for i in y_te],
        "pred": [BIN_LABELS[i] for i in final_pred],
        "prob_Clear Reply": last_probs[:, 0].round(4),
        "prob_Not Clear Reply": last_probs[:, 1].round(4),
    })
    name = f"dataeff_roberta_ft_f{int(round(frac * 100)):03d}_s{SEED}"
    pred_df.to_csv(os.path.join(RESULTS_DIR, f"predictions_{name}.csv"),
                   index=False, encoding="utf-8")
    row = {
        "model": "roberta_ft", "fraction": frac, "n_train": n_train, "seed": SEED,
        "accuracy": m_final["accuracy"], "macro_f1": m_final["macro_f1"],
        "macro_p": m_final["macro_p"], "macro_r": m_final["macro_r"],
        "f1_clear": m_final["per_class"]["Clear Reply"]["f1"],
        "f1_notclear": m_final["per_class"]["Not Clear Reply"]["f1"],
        "sec": round(sec, 2),
    }
    runs.append({"row": row, "metrics": m_final, "log": ep_log})
    print(f"  final: acc={m_final['accuracy']:.4f} macro-F1={m_final['macro_f1']:.4f} ({sec:.1f}s)", flush=True)

out = {
    "config": {"model": "distilroberta-base", "max_len": 128, "batch_size": 32,
               "lr": 2e-5, "epochs": 3, "weight_decay": 0.01, "warmup": 0.1,
               "seed": SEED, "selection": "fixed 3 epochs (no early stopping)",
               "sampling": "same stratified indices as 07_data_efficiency.py"},
    "runs": runs,
}
with open(os.path.join(RESULTS_DIR, "data_efficiency_roberta_results.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("done", flush=True)
