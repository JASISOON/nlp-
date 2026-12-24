# -*- coding: utf-8 -*-
"""Step 7: 数据效率扩展实验 —— 在迁移数据 QNLI 上比较 10% / 30% / 100% 标注数据。

对比两种模型：
1. TF-IDF + LogisticRegression（传统基线）
2. SentenceTransformer(all-MiniLM-L6-v2) 特征 + LogisticRegression（预训练表示）

0% 参照点：在 QEvasion 上训练、直接迁移到 QNLI 的零样本结果。
每个比例除 100% 外使用 3 个采样种子（42/43/44）报告均值±标准差。
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import BASE, evaluate, load_processed

SEED = 42
FRACTIONS = [0.10, 0.30, 1.00]
SUBSAMPLE_SEEDS = [42, 43, 44]
BIN_LABELS = ["Clear Reply", "Not Clear Reply"]
RESULTS_DIR = os.path.join(BASE, "results")
FIG_DIR = os.path.join(BASE, "figures")


def truncate_words(text, max_words=512):
    return " ".join(str(text).replace("[SEP]", " ||| ").split()[:max_words])


rng_global = np.random.RandomState(SEED)
np.random.seed(SEED)

qtr = load_processed("qnli_train.csv")
qte = load_processed("qnli_test.csv")
ev_tr = load_processed("qevasion_train.csv")

qtr["text_trunc"] = qtr["text"].map(truncate_words)
qte["text_trunc"] = qte["text"].map(truncate_words)
ev_tr["text_trunc"] = ev_tr["text"].map(truncate_words)

texts_tr = qtr["text_trunc"].values
texts_te = qte["text_trunc"].values
y_tr = qtr["label_id"].values.astype(int)
y_te = qte["label_id"].values.astype(int)
y_ev = ev_tr["label"].map(
    {"Clear Reply": 0, "Ambivalent Reply": 1, "Clear Non-Reply": 2}).values.astype(int)
# 原任务 3 类 → 二分类：Clear Reply 视为“包含答案”，其余为“不包含”
y_ev_bin = np.where(y_ev == 0, 0, 1)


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


def metrics_to_row(model, frac, n_train, seed, m, sec):
    row = {
        "model": model, "fraction": frac, "n_train": n_train, "seed": seed,
        "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
        "macro_p": m["macro_p"], "macro_r": m["macro_r"],
        "sec": round(sec, 2),
    }
    for lab in BIN_LABELS:
        pc = m["per_class"][lab]
        key = "f1_" + ("clear" if lab == "Clear Reply" else "notclear")
        row[key] = pc["f1"]
    return row


def save_pred(model, frac, seed, probs, pred):
    df = pd.DataFrame({
        "id": np.arange(len(y_te)),
        "question": qte["question"],
        "answer": qte["interview_answer"],
        "gold": [BIN_LABELS[i] for i in y_te],
        "pred": [BIN_LABELS[i] for i in pred],
        "prob_Clear Reply": probs[:, 0].round(4),
        "prob_Not Clear Reply": probs[:, 1].round(4),
    })
    name = f"dataeff_{model}_f{int(round(frac * 100)):03d}_s{seed}"
    df.to_csv(os.path.join(RESULTS_DIR, f"predictions_{name}.csv"),
              index=False, encoding="utf-8")


# ============ 0% 参照：零样本直接迁移 ============
print(">>> zero-shot / direct transfer", flush=True)
all_rows = []

# TF-IDF + LR: 在 QEvasion 上训练（3 类），直接预测 QNLI 后映射为二分类
t0 = time.time()
vec_ev = TfidfVectorizer(lowercase=True, sublinear_tf=True, min_df=2, max_features=80000,
                         ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
X_ev = vec_ev.fit_transform(ev_tr["text_trunc"])
clf_ev = LogisticRegression(C=2.0, max_iter=2000, random_state=SEED, class_weight="balanced")
clf_ev.fit(X_ev, y_ev)
probs_ev = clf_ev.predict_proba(vec_ev.transform(texts_te))
pred_ev_bin = np.where(probs_ev.argmax(1) == 0, 0, 1)
m_tfidf_zero = evaluate(y_te, pred_ev_bin, BIN_LABELS)
probs_bin = np.stack([probs_ev[:, 0], 1 - probs_ev[:, 0]], axis=1)
save_pred("tfidf_lr", 0.0, SEED, probs_bin, pred_ev_bin)
all_rows.append(metrics_to_row("tfidf_lr", 0.0, 0, SEED, m_tfidf_zero, time.time() - t0))
print("tfidf zero-shot:", m_tfidf_zero["macro_f1"], flush=True)

# SentenceTransformer 特征
import torch
from sentence_transformers import SentenceTransformer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEVICE)


def encode_features(df, batch=128):
    q = st.encode(df["question"].astype(str).tolist(), batch_size=batch,
                  normalize_embeddings=True, show_progress_bar=False)
    a = st.encode(df["interview_answer"].astype(str).tolist(), batch_size=batch,
                  normalize_embeddings=True, show_progress_bar=False)
    return np.concatenate([q, a, np.abs(q - a), q * a], axis=1)


t1 = time.time()
Xq_tr = encode_features(qtr)
Xq_te = encode_features(qte)
X_ev_st = encode_features(ev_tr)
print(f"ST encode done in {time.time() - t1:.1f}s, dim={Xq_tr.shape[1]}", flush=True)

clf_st_zero = LogisticRegression(C=2.0, max_iter=3000, random_state=SEED, class_weight="balanced")
clf_st_zero.fit(X_ev_st, y_ev)  # 与原任务一致的三分类训练
probs3 = clf_st_zero.predict_proba(Xq_te)
pred_st_zero = np.where(probs3.argmax(1) == 0, 0, 1)
probs_st_zero = np.stack([probs3[:, 0], 1 - probs3[:, 0]], axis=1)
m_st_zero = evaluate(y_te, pred_st_zero, BIN_LABELS)
save_pred("st_lr", 0.0, SEED, probs_st_zero, pred_st_zero)
all_rows.append(metrics_to_row("st_lr", 0.0, 0, SEED, m_st_zero, time.time() - t1))
print("st zero-shot:", m_st_zero["macro_f1"], flush=True)

# ============ 10% / 30% / 100% ============
for frac in FRACTIONS:
    seeds = [SEED] if frac >= 1.0 else SUBSAMPLE_SEEDS
    for seed in seeds:
        idx = stratified_subsample(y_tr, frac, seed)
        n_train = len(idx)
        print(f">>> frac={frac} seed={seed} n_train={n_train}", flush=True)

        # --- TF-IDF + LR ---
        t0 = time.time()
        vec = TfidfVectorizer(lowercase=True, sublinear_tf=True, min_df=2, max_features=80000,
                              ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
        X_sub = vec.fit_transform(texts_tr[idx])
        clf = LogisticRegression(C=2.0, max_iter=2000, random_state=seed, class_weight="balanced")
        clf.fit(X_sub, y_tr[idx])
        probs = clf.predict_proba(vec.transform(texts_te))
        pred = probs.argmax(1)
        m = evaluate(y_te, pred, BIN_LABELS)
        sec = time.time() - t0
        save_pred("tfidf_lr", frac, seed, probs, pred)
        all_rows.append(metrics_to_row("tfidf_lr", frac, n_train, seed, m, sec))
        print(f"  tfidf_lr: acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f} ({sec:.1f}s)", flush=True)

        # --- ST + LR ---
        t0 = time.time()
        clf = LogisticRegression(C=2.0, max_iter=3000, random_state=seed, class_weight="balanced")
        clf.fit(Xq_tr[idx], y_tr[idx])
        probs = clf.predict_proba(Xq_te)
        pred = probs.argmax(1)
        m = evaluate(y_te, pred, BIN_LABELS)
        sec = time.time() - t0
        save_pred("st_lr", frac, seed, probs, pred)
        all_rows.append(metrics_to_row("st_lr", frac, n_train, seed, m, sec))
        print(f"  st_lr:    acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f} ({sec:.1f}s)", flush=True)

df = pd.DataFrame(all_rows)
df.to_csv(os.path.join(RESULTS_DIR, "data_efficiency_runs.csv"), index=False, encoding="utf-8")

# ============ 汇总 mean±std ============
summary = {}
for model in ["tfidf_lr", "st_lr"]:
    summary[model] = {}
    for frac in [0.0] + FRACTIONS:
        sub = df[(df["model"] == model) & (df["fraction"] == frac)]
        entry = {"n_train": int(sub["n_train"].iloc[0]),
                 "n_seeds": int(len(sub))}
        for col in ["accuracy", "macro_f1", "macro_p", "macro_r",
                    "f1_clear", "f1_notclear", "sec"]:
            entry[col + "_mean"] = round(float(sub[col].mean()), 4)
            entry[col + "_std"] = round(float(sub[col].std(ddof=0)), 4)
        # 代表性种子 42 的完整指标（含混淆矩阵与类别级）
        if frac == 0.0:
            seed_mask = sub["seed"] == SEED
        else:
            seed_mask = sub["seed"] == SEED
        entry["detail_seed42"] = sub[seed_mask].iloc[0].to_dict()
        summary[model][f"{int(round(frac * 100))}%"] = entry

out = {
    "config": {
        "dataset": "QNLI (SetFit/qnli, 20000 train / 5463 test)",
        "fractions": FRACTIONS, "subsample_seeds": SUBSAMPLE_SEEDS,
        "sampling": "stratified by label_id, fixed RandomState(seed)",
        "tfidf_lr": {"ngram_range": [1, 2], "max_features": 80000, "min_df": 2,
                     "sublinear_tf": True, "C": 2.0, "class_weight": "balanced"},
        "st_lr": {"model": "sentence-transformers/all-MiniLM-L6-v2",
                  "features": "[u, v, |u-v|, u*v] (1536 dim)",
                  "C": 2.0, "class_weight": "balanced"},
        "zero_shot": "train 3-class model on QEvasion, map Clear Reply vs rest, test on QNLI",
        "random_state": SEED,
    },
    "summary": summary,
    "runs": df.to_dict(orient="records"),
}
with open(os.path.join(RESULTS_DIR, "data_efficiency_results.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

# ============ 学习曲线图 ============
fracs_plot = [0.0, 0.10, 0.30, 1.00]
x_labels = ["0%\n(zero-shot)", "10%", "30%", "100%"]
x = np.arange(len(fracs_plot))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
colors = {"tfidf_lr": "#4C72B0", "st_lr": "#DD8452"}
names = {"tfidf_lr": "TF-IDF + LR", "st_lr": "MiniLM + LR"}
for model in ["tfidf_lr", "st_lr"]:
    f1_mean = [summary[model][f"{int(round(f*100))}%"]["macro_f1_mean"] for f in fracs_plot]
    f1_std = [summary[model][f"{int(round(f*100))}%"]["macro_f1_std"] for f in fracs_plot]
    acc_mean = [summary[model][f"{int(round(f*100))}%"]["accuracy_mean"] for f in fracs_plot]
    acc_std = [summary[model][f"{int(round(f*100))}%"]["accuracy_std"] for f in fracs_plot]
    axes[0].errorbar(x, f1_mean, yerr=f1_std, marker="o", capsize=4, lw=2,
                     color=colors[model], label=names[model])
    axes[1].errorbar(x, acc_mean, yerr=acc_std, marker="o", capsize=4, lw=2,
                     color=colors[model], label=names[model])
for ax, title, ylabel in [(axes[0], "Macro-F1", "Macro-F1"),
                          (axes[1], "Accuracy", "Accuracy")]:
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Fraction of labeled QNLI training data")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title} vs. labeled data fraction (mean±std, 3 seeds)")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend()
    ax.set_ylim(0.0, 0.9)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_data_efficiency.png"))
plt.close()
print("figure saved:", os.path.join(FIG_DIR, "fig_data_efficiency.png"))
print(df.to_string(index=False))
