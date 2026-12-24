# -*- coding: utf-8 -*-
"""Step 3: 预训练表示模型
A) Sentence Transformer (all-MiniLM-L6-v2) 编码文本对 + 逻辑回归
B) DistilRoBERTa 句对微调（基础版 & 类别加权 + 长文本改进版）
"""
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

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
y_train = train["label"].map(LABEL2ID).values
y_test = test["label"].map(LABEL2ID).values

timings = {}

# ============================================================
# A) Sentence Transformer + Logistic Regression
# ============================================================
print("=== [A] SentenceTransformer + LR ===")
t0 = time.time()
from sentence_transformers import SentenceTransformer

st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEVICE)
q_tr = st.encode(train["question"].astype(str).tolist(), batch_size=64,
                 normalize_embeddings=True, show_progress_bar=False)
a_tr = st.encode(train["interview_answer"].astype(str).tolist(), batch_size=64,
                 normalize_embeddings=True, show_progress_bar=False)
q_te = st.encode(test["question"].astype(str).tolist(), batch_size=64,
                 normalize_embeddings=True, show_progress_bar=False)
a_te = st.encode(test["interview_answer"].astype(str).tolist(), batch_size=64,
                 normalize_embeddings=True, show_progress_bar=False)

# 联合编码：question [SEP] answer 作为单句
joint_tr = st.encode(train["text"].astype(str).tolist(), batch_size=64,
                     normalize_embeddings=True, show_progress_bar=False)
joint_te = st.encode(test["text"].astype(str).tolist(), batch_size=64,
                     normalize_embeddings=True, show_progress_bar=False)

def pair_features(q, a):
    return np.concatenate([q, a, np.abs(q - a), q * a], axis=1)

feat = {
    "st_pair_lr": (pair_features(q_tr, a_tr), pair_features(q_te, a_te)),
    "st_joint_lr": (joint_tr, joint_te),
}

# 分组 5 折交叉验证选择特征组合与 class_weight
groups = train["url"].fillna("na").astype(str).values
gkf = GroupKFold(n_splits=5)
best_cfg, best_cv = None, -1
cv_scores = {}
for fname, (Xtr, Xte) in feat.items():
    for cw in (None, "balanced"):
        f1s = []
        for tr_idx, va_idx in gkf.split(Xtr, y_train, groups):
            clf = LogisticRegression(C=2.0, max_iter=2000, random_state=SEED, class_weight=cw)
            clf.fit(Xtr[tr_idx], y_train[tr_idx])
            f1s.append(evaluate(y_train[va_idx], clf.predict(Xtr[va_idx]), LABELS)["macro_f1"])
        key = f"{fname}_cw-{cw}"
        cv_scores[key] = {"mean": round(float(np.mean(f1s)), 4), "std": round(float(np.std(f1s)), 4)}
        print(key, cv_scores[key])
        if np.mean(f1s) > best_cv:
            best_cv, best_cfg = float(np.mean(f1s)), (fname, cw)

print("best ST config:", best_cfg, "cv macro-F1:", best_cv)
fname, cw = best_cfg
Xtr, Xte = feat[fname]
clf = LogisticRegression(C=2.0, max_iter=2000, random_state=SEED, class_weight=cw)
clf.fit(Xtr, y_train)
probs = clf.predict_proba(Xte)
pred = probs.argmax(1)
m = evaluate(y_test, pred, LABELS)
pred_df = pd.DataFrame({
    "id": test["index"], "question": test["question"], "answer": test["interview_answer"],
    "gold": test["label"], "pred": [ID2LABEL[p] for p in pred],
    "prob_Clear Reply": probs[:, 0].round(4),
    "prob_Ambivalent Reply": probs[:, 1].round(4),
    "prob_Clear Non-Reply": probs[:, 2].round(4),
})
save_results("pretrained_st_lr", m, pred_df)
plot_confusion(m, "pretrained_st_lr", "Confusion matrix - SentenceTransformer+LR")
timings["st_lr"] = {"sec": round(time.time() - t0, 1),
                    "feature_dim": int(Xtr.shape[1]), "best_config": f"{fname}, class_weight={cw}"}
print("st_lr test:", m["accuracy"], m["macro_f1"], "time", timings["st_lr"])
with open(os.path.join(BASE, "results", "cv_st.json"), "w", encoding="utf-8") as f:
    json.dump(cv_scores, f, ensure_ascii=False, indent=2)

# ============================================================
# B) DistilRoBERTa 句对微调
# ============================================================
print("=== [B] DistilRoBERTa fine-tune ===")
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)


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


def run_finetune(name, max_len=256, epochs=3, class_weight=False, lr=2e-5,
                 batch_size=16, use_val=True):
    t_start = time.time()
    tokenizer = AutoTokenizer.from_pretrained("distilroberta-base")
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilroberta-base", num_labels=3).to(DEVICE)

    # 按 url 分组划分 10% 验证集（避免同一访谈泄漏）
    rng = np.random.RandomState(SEED)
    uniq_urls = pd.Series(groups).drop_duplicates().values
    rng.shuffle(uniq_urls)
    val_urls = set(uniq_urls[:max(1, int(len(uniq_urls) * 0.1))])
    val_mask = np.array([g in val_urls for g in groups])
    if not use_val or val_mask.all():
        val_mask = np.zeros(len(train), dtype=bool)
    tr_df = train[~val_mask].reset_index(drop=True)
    va_df = train[val_mask].reset_index(drop=True)
    y_tr_fit = tr_df["label"].map(LABEL2ID).values
    y_va_fit = va_df["label"].map(LABEL2ID).values
    print(f"[{name}] train={len(tr_df)} val={len(va_df)} max_len={max_len} epochs={epochs} cw={class_weight}")

    tr_loader = DataLoader(PairDataset(tr_df["question"], tr_df["interview_answer"], y_tr_fit),
                           batch_size=batch_size, shuffle=True,
                           collate_fn=lambda b: collate(b, tokenizer, max_len))
    va_loader = DataLoader(PairDataset(va_df["question"], va_df["interview_answer"], y_va_fit),
                           batch_size=32, shuffle=False,
                           collate_fn=lambda b: collate(b, tokenizer, max_len)) if len(va_df) else None

    # 类别权重
    cw_tensor = None
    if class_weight:
        counts = np.bincount(y_tr_fit, minlength=3)
        w = len(y_tr_fit) / (3.0 * counts)
        cw_tensor = torch.tensor(w, dtype=torch.float).to(DEVICE)
        print("class weights:", w.round(3).tolist())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(tr_loader) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * 0.1), total_steps)

    best_state, best_f1 = None, -1
    log = []
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for step, batch in enumerate(tr_loader, 1):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            labels = batch.pop("labels")
            out = model(**batch)
            logits = out.logits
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
        ep_log = {"epoch": ep, "train_loss": round(avg_loss, 4)}
        if va_loader is not None:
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
            ep_log.update({"val_acc": va_metrics["accuracy"], "val_macro_f1": va_metrics["macro_f1"]})
            if va_metrics["macro_f1"] > best_f1:
                best_f1 = va_metrics["macro_f1"]
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        log.append(ep_log)
        print(ep_log)

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[{name}] loaded best val macro-F1={best_f1:.4f}")

    # 在测试集上评估
    te_loader = DataLoader(PairDataset(test["question"], test["interview_answer"], None),
                           batch_size=32, shuffle=False,
                           collate_fn=lambda b: collate(b, tokenizer, max_len))
    model.eval()
    all_logits = []
    with torch.no_grad():
        for batch in te_loader:
            logits = model(**batch).logits
            all_logits.append(logits.cpu())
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
    print(f"[{name}] test: acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f} time={timings[name]['sec']}s")
    return m


m_base = run_finetune("pretrained_roberta_ft", max_len=256, epochs=2, class_weight=False, lr=2e-5)
m_imp = run_finetune("pretrained_roberta_ft_improved", max_len=384, epochs=3, class_weight=True, lr=2e-5)

with open(os.path.join(BASE, "results", "timings_pretrained.json"), "w", encoding="utf-8") as f:
    json.dump(timings, f, ensure_ascii=False, indent=2)
print("done")
