# -*- coding: utf-8 -*-
"""Step 4: 跨场景迁移实验 —— QNLI (question + sentence → 是否包含答案)
统一字段适配器：text_a=question, text_b=answer, label=binary
对比：原方法基线 / 迁移数据基线 / 直接迁移 / 适配后训练
"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import BASE, LABELS, evaluate, load_processed, plot_confusion, save_results

SEED = 42
BIN_LABELS = ["Clear Reply", "Not Clear Reply"]  # 0=包含答案(Entailment), 1=不包含

train = load_processed("qevasion_train.csv")
test = load_processed("qevasion_test.csv")
qtr = load_processed("qnli_train.csv")
qte = load_processed("qnli_test.csv")


def truncate_words(text, max_words=512):
    return " ".join(str(text).replace("[SEP]", " ||| ").split()[:max_words])


train["text_trunc"] = train["text"].map(truncate_words)
test["text_trunc"] = test["text"].map(truncate_words)
qtr["text_trunc"] = qtr["text"].map(truncate_words)
qte["text_trunc"] = qte["text"].map(truncate_words)

# 原始任务 3 类 → 二分类映射：Clear Reply 视为“包含答案/清晰回答”，其余视为“非清晰回答”
def map3to2(label_id):
    return 0 if label_id == 0 else 1

y_ev_tr = train["label_id"] if "label_id" in train.columns else train["label"].map(
    {"Clear Reply": 0, "Ambivalent Reply": 1, "Clear Non-Reply": 2}).values
y_ev_te = test["label"].map({"Clear Reply": 0, "Ambivalent Reply": 1, "Clear Non-Reply": 2}).values
y_q_tr = qtr["label_id"].values
y_q_te = qte["label_id"].values

results = {}
timings = {}

# ---------- 原方法：TF-IDF + LR，在 QEvasion 上训练 ----------
t0 = time.time()
vec = TfidfVectorizer(lowercase=True, sublinear_tf=True, min_df=2, max_features=80000,
                      ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
X_ev = vec.fit_transform(train["text_trunc"])
clf = LogisticRegression(C=2.0, max_iter=2000, random_state=SEED, class_weight="balanced")
clf.fit(X_ev, y_ev_tr)

# 原任务基线（3 类）
probs_ev = clf.predict_proba(vec.transform(test["text_trunc"]))
pred_ev = probs_ev.argmax(1)
m_orig = evaluate(y_ev_te, pred_ev, LABELS)
results["original_baseline"] = m_orig

# 直接迁移：对 QNLI 测试集零样本预测，再映射为二分类
probs_q = clf.predict_proba(vec.transform(qte["text_trunc"]))
# 二分类概率 = P(Clear Reply)
pred_3 = probs_q.argmax(1)
pred_bin = np.array([map3to2(p) for p in pred_3])
m_direct = evaluate(y_q_te, pred_bin, BIN_LABELS)
results["direct_transfer"] = m_direct
pred_df = pd.DataFrame({
    "id": qte.index, "question": qte["question"], "answer": qte["interview_answer"],
    "gold": [BIN_LABELS[i] for i in y_q_te],
    "pred": [BIN_LABELS[i] for i in pred_bin],
    "prob_Clear Reply": probs_q[:, 0].round(4),
    "prob_Ambivalent Reply": probs_q[:, 1].round(4),
    "prob_Clear Non-Reply": probs_q[:, 2].round(4),
})
save_results("transfer_direct", m_direct, pred_df)
plot_confusion(m_direct, "transfer_direct", "Direct transfer (QEvasion TF-IDF+LR -> QNLI)")

# ---------- 迁移数据基线：同样的 TF-IDF + LR，在 QNLI 训练集上训练 ----------
vec2 = TfidfVectorizer(lowercase=True, sublinear_tf=True, min_df=2, max_features=80000,
                       ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
X_q = vec2.fit_transform(qtr["text_trunc"])
clf2 = LogisticRegression(C=2.0, max_iter=2000, random_state=SEED, class_weight="balanced")
clf2.fit(X_q, y_q_tr)
probs_qb = clf2.predict_proba(vec2.transform(qte["text_trunc"]))
pred_qb = probs_qb.argmax(1)
m_base = evaluate(y_q_te, pred_qb, BIN_LABELS)
results["transfer_baseline"] = m_base
pred_df = pd.DataFrame({
    "id": qte.index, "question": qte["question"], "answer": qte["interview_answer"],
    "gold": [BIN_LABELS[i] for i in y_q_te],
    "pred": [BIN_LABELS[i] for i in pred_qb],
    "prob_Clear Reply": probs_qb[:, 0].round(4),
    "prob_Not Clear Reply": probs_qb[:, 1].round(4),
})
save_results("transfer_baseline", m_base, pred_df)
plot_confusion(m_base, "transfer_baseline", "Transfer baseline (TF-IDF+LR trained on QNLI)")

# ---------- 适配后训练：统一适配器 + SentenceTransformer 特征 + LR，在 QNLI 上训练 ----------
t1 = time.time()
from sentence_transformers import SentenceTransformer
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEVICE)

def encode_pair(df, batch=128):
    q = st.encode(df["question"].astype(str).tolist(), batch_size=batch,
                  normalize_embeddings=True, show_progress_bar=False)
    a = st.encode(df["interview_answer"].astype(str).tolist(), batch_size=batch,
                  normalize_embeddings=True, show_progress_bar=False)
    return np.concatenate([q, a, np.abs(q - a), q * a], axis=1)

Xq_tr = encode_pair(qtr)
Xq_te = encode_pair(qte)
clf3 = LogisticRegression(C=2.0, max_iter=3000, random_state=SEED, class_weight="balanced")
clf3.fit(Xq_tr, y_q_tr)
probs_qs = clf3.predict_proba(Xq_te)
pred_qs = probs_qs.argmax(1)
m_adapt = evaluate(y_q_te, pred_qs, BIN_LABELS)
results["transfer_adapted"] = m_adapt
pred_df = pd.DataFrame({
    "id": qte.index, "question": qte["question"], "answer": qte["interview_answer"],
    "gold": [BIN_LABELS[i] for i in y_q_te],
    "pred": [BIN_LABELS[i] for i in pred_qs],
    "prob_Clear Reply": probs_qs[:, 0].round(4),
    "prob_Not Clear Reply": probs_qs[:, 1].round(4),
})
save_results("transfer_adapted", m_adapt, pred_df)
plot_confusion(m_adapt, "transfer_adapted", "Adapted training (ST+LR on QNLI)")

timings["transfer_total_sec"] = round(time.time() - t0, 1)
timings["adapted_sec"] = round(time.time() - t1, 1)

with open(os.path.join(BASE, "results", "transfer_results.json"), "w", encoding="utf-8") as f:
    json.dump({"results": results, "timings": timings,
               "adapter": {"text_a": "text1/question", "text_b": "text2/sentence",
                           "label": {"0": "Entailment -> Clear Reply",
                                     "1": "Not Entailment -> Not Clear Reply"}}},
              f, ensure_ascii=False, indent=2)
for k, v in results.items():
    print(f"{k}: acc={v['accuracy']:.4f} macro-F1={v['macro_f1']:.4f}")
