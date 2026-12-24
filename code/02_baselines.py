# -*- coding: utf-8 -*-
"""Step 2: 传统基线 —— 多数类基线 + TF-IDF + Logistic Regression (unigram vs unigram+bigram)"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from common import (BASE, ID2LABEL, LABEL2ID, LABELS, evaluate, load_processed,
                    plot_confusion, save_results)

SEED = 42
np.random.seed(SEED)

train = load_processed("qevasion_train.csv")
test = load_processed("qevasion_test.csv")


def truncate_words(text, max_words=512):
    return " ".join(str(text).replace("[SEP]", " ||| ").split()[:max_words])


train["text_trunc"] = train["text"].map(truncate_words)
test["text_trunc"] = test["text"].map(truncate_words)

y_train = train["label"].map(LABEL2ID).values
y_test = test["label"].map(LABEL2ID).values

results = {}
timings = {}

# ---------------- 多数类基线 ----------------
majority = pd.Series(y_train).value_counts().idxmax()
pred_major = np.full_like(y_test, majority)
m = evaluate(y_test, pred_major, LABELS)
pred_df = pd.DataFrame({
    "id": test["index"], "question": test["question"], "answer": test["interview_answer"],
    "gold": test["label"], "pred": [ID2LABEL[p] for p in pred_major]})
save_results("majority", m, pred_df)
plot_confusion(m, "majority")
results["majority"] = m
print("majority:", m["accuracy"], m["macro_f1"])

# ---------------- TF-IDF + LR ----------------
configs = {
    "tfidf_lr_uni": dict(ngram_range=(1, 1), class_weight=None),
    "tfidf_lr_uni_bi": dict(ngram_range=(1, 2), class_weight=None),
    "tfidf_lr_uni_bi_balanced": dict(ngram_range=(1, 2), class_weight="balanced"),
}

# 按 url 分组做 5 折交叉验证（避免同一采访泄漏），用于选择配置
groups = train["url"].fillna("na").astype(str).values
gkf = GroupKFold(n_splits=5)

cv_summary = {}
for name, cfg in configs.items():
    t0 = time.time()
    fold_f1 = []
    for tr_idx, va_idx in gkf.split(train, y_train, groups):
        vec = TfidfVectorizer(lowercase=True, sublinear_tf=True, min_df=2,
                              max_features=80000, ngram_range=cfg["ngram_range"],
                              token_pattern=r"(?u)\b\w+\b")
        X_tr = vec.fit_transform(train["text_trunc"].iloc[tr_idx])
        X_va = vec.transform(train["text_trunc"].iloc[va_idx])
        clf = LogisticRegression(C=2.0, max_iter=2000, random_state=SEED,
                                 class_weight=cfg["class_weight"])
        clf.fit(X_tr, y_train[tr_idx])
        p_va = clf.predict(X_va)
        fold_f1.append(evaluate(y_train[va_idx], p_va, LABELS)["macro_f1"])
    cv_mean, cv_std = float(np.mean(fold_f1)), float(np.std(fold_f1))
    cv_summary[name] = {"cv_macro_f1_mean": round(cv_mean, 4), "cv_macro_f1_std": round(cv_std, 4),
                        "folds": [round(x, 4) for x in fold_f1]}
    print(f"{name}: CV macro-F1 = {cv_mean:.4f} ± {cv_std:.4f}")

    # 在完整训练集上重训并评估官方测试集
    vec = TfidfVectorizer(lowercase=True, sublinear_tf=True, min_df=2,
                          max_features=80000, ngram_range=cfg["ngram_range"],
                          token_pattern=r"(?u)\b\w+\b")
    X_tr = vec.fit_transform(train["text_trunc"])
    X_te = vec.transform(test["text_trunc"])
    clf = LogisticRegression(C=2.0, max_iter=2000, random_state=SEED,
                             class_weight=cfg["class_weight"])
    t1 = time.time()
    clf.fit(X_tr, y_train)
    train_time = time.time() - t1
    probs = clf.predict_proba(X_te)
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
    results[name] = m
    timings[name] = {"total_sec": round(time.time() - t0, 1),
                     "fit_sec": round(train_time, 2),
                     "n_features": int(X_tr.shape[1])}
    print(f"{name}: test acc={m['accuracy']:.4f}, macro-F1={m['macro_f1']:.4f}, "
          f"features={X_tr.shape[1]}, time={timings[name]['total_sec']}s")

with open(os.path.join(BASE, "results", "cv_tfidf.json"), "w", encoding="utf-8") as f:
    json.dump(cv_summary, f, ensure_ascii=False, indent=2)
with open(os.path.join(BASE, "results", "timings_baselines.json"), "w", encoding="utf-8") as f:
    json.dump(timings, f, ensure_ascii=False, indent=2)
with open(os.path.join(BASE, "results", "metrics_baselines.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("saved results/metrics_baselines.json")
