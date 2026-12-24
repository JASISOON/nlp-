# -*- coding: utf-8 -*-
"""Step 1: 数据准备 + 探索性数据分析 (QEvasion + 迁移数据 QNLI)"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")
BASE = os.path.dirname(os.path.abspath(__file__))
OUT_FIG = os.path.join(BASE, "figures")
OUT_PROC = os.path.join(BASE, "processed")
os.makedirs(OUT_FIG, exist_ok=True)
os.makedirs(OUT_PROC, exist_ok=True)

# ---------- QEvasion ----------
train = pd.read_parquet(os.path.join(BASE, "data/QEvasion/data/train-00000-of-00001.parquet"))
test = pd.read_parquet(os.path.join(BASE, "data/QEvasion/data/test-00000-of-00001.parquet"))

# 标签映射：数据集中 Ambivalent 对应三分类的 Ambivalent Reply
LABEL_MAP = {"Clear Reply": "Clear Reply",
             "Ambivalent": "Ambivalent Reply",
             "Clear Non-Reply": "Clear Non-Reply"}
LABELS = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]

for df in (train, test):
    df["label"] = df["clarity_label"].map(LABEL_MAP)
    df["q_len"] = df["question"].astype(str).str.split().str.len()
    df["a_len"] = df["interview_answer"].astype(str).str.split().str.len()
    df["text"] = df["question"].astype(str).str.strip() + " [SEP] " + df["interview_answer"].astype(str).str.strip()

# ---------- QNLI (跨场景迁移) ----------
def load_qnli(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            lab = str(d.get("label"))
            if lab in ("0", "1"):
                rows.append({
                    "question": d["text1"], "interview_answer": d["text2"],
                    "label_id": int(lab),
                    "label": "Entailment" if lab == "0" else "Not Entailment",
                })
    return pd.DataFrame(rows)

qnli_train_full = load_qnli(os.path.join(BASE, "data/qnli/train.jsonl"))
qnli_test = load_qnli(os.path.join(BASE, "data/qnli/validation.jsonl"))
# 固定随机种子抽样 20000 条做迁移训练集
qnli_train = qnli_train_full.sample(n=20000, random_state=42).reset_index(drop=True)
for df in (qnli_train, qnli_test):
    df["q_len"] = df["question"].astype(str).str.split().str.len()
    df["a_len"] = df["interview_answer"].astype(str).str.split().str.len()
    df["text"] = df["question"].astype(str).str.strip() + " [SEP] " + df["interview_answer"].astype(str).str.strip()

# ---------- 统计 ----------
def stats(df):
    return {
        "n": int(len(df)),
        "missing_core": int(df[["question", "interview_answer", "clarity_label"]].isna().sum().sum()) if "clarity_label" in df else int(df[["question", "interview_answer"]].isna().sum().sum()),
        "empty_text": int((df["question"].astype(str).str.strip() == "").sum() + (df["interview_answer"].astype(str).str.strip() == "").sum()),
        "avg_q_len": round(float(df["q_len"].mean()), 2),
        "avg_a_len": round(float(df["a_len"].mean()), 2),
        "median_q_len": float(df["q_len"].median()),
        "median_a_len": float(df["a_len"].median()),
        "duplicate_qa": int(df.duplicated(subset=["question", "interview_answer"]).sum()),
    }

summary = {
    "date": "2026-12-15",
    "dataset": "ailsntua/QEvasion (snapshot main, 2025-10-01)",
    "label_map": {"Clear Reply": "Clear Reply", "Ambivalent": "Ambivalent Reply", "Clear Non-Reply": "Clear Non-Reply"},
    "train": stats(train), "test": stats(test),
    "qnli_train": stats(qnli_train), "qnli_test": stats(qnli_test),
    "train_label_counts": train["label"].value_counts().reindex(LABELS).fillna(0).astype(int).to_dict(),
    "test_label_counts": test["label"].value_counts().reindex(LABELS).fillna(0).astype(int).to_dict(),
    "train_evasion_counts": train["evasion_label"].value_counts().to_dict(),
    "test_evasion_missing": int(test["evasion_label"].isna().sum()),
    "president_counts": train["president"].value_counts().to_dict(),
    "title_unique": int(train["title"].nunique()),
    "url_unique_train": int(train["url"].nunique()), "url_unique_test": int(test["url"].nunique()),
    "qa_overlap_train_test": int(len(set(train["question"].astype(str) + "||" + train["interview_answer"].astype(str)) &
                                  set(test["question"].astype(str) + "||" + test["interview_answer"].astype(str)))),
    "url_overlap_train_test": int(len(set(train["url"].dropna()) & set(test["url"].dropna()))),
    "train_dup_examples": int(train.duplicated(subset=["question", "interview_answer"]).sum()),
    "test_fields_missing": [c for c in test.columns if test[c].isna().all()],
}
with open(os.path.join(BASE, "data_stats.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

# ---------- 保存统一样本 ----------
cols = ["question", "interview_answer", "label", "text", "q_len", "a_len", "evasion_label", "president", "title", "url", "index"]
train[cols].to_csv(os.path.join(OUT_PROC, "qevasion_train.csv"), index=False, encoding="utf-8")
test[["question", "interview_answer", "label", "text", "q_len", "a_len", "url", "index"]].to_csv(
    os.path.join(OUT_PROC, "qevasion_test.csv"), index=False, encoding="utf-8")
qnli_train[["question", "interview_answer", "label", "label_id", "text", "q_len", "a_len"]].to_csv(
    os.path.join(OUT_PROC, "qnli_train.csv"), index=False, encoding="utf-8")
qnli_test[["question", "interview_answer", "label", "label_id", "text", "q_len", "a_len"]].to_csv(
    os.path.join(OUT_PROC, "qnli_test.csv"), index=False, encoding="utf-8")

# ---------- 图1: clarity_label 分布 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (name, df) in zip(axes, [("Train", train), ("Test", test)]):
    counts = df["label"].value_counts().reindex(LABELS).fillna(0)
    bars = ax.bar(LABELS, counts.values, color=["#4C72B0", "#DD8452", "#55A868"])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + max(counts.values) * 0.01, f"{int(v)}\n({v/len(df)*100:.1f}%)",
                ha="center", va="bottom", fontsize=8)
    ax.set_title(f"{name} clarity_label distribution")
    ax.set_ylabel("Count")
    ax.set_ylim(0, max(counts.values) * 1.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG, "fig1_clarity_dist.png"), dpi=150)
plt.close()

# ---------- 图2: evasion_label 分布 (train) ----------
plt.figure(figsize=(10, 4.5))
ev = train["evasion_label"].value_counts()
bars = plt.bar(ev.index, ev.values, color=sns.color_palette("viridis", len(ev)))
for b, v in zip(bars, ev.values):
    plt.text(b.get_x() + b.get_width() / 2, v + 8, str(int(v)), ha="center", va="bottom", fontsize=8)
plt.xticks(rotation=25, ha="right")
plt.title("Train evasion_label distribution (9 fine-grained classes)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG, "fig2_evasion_dist.png"), dpi=150)
plt.close()

# ---------- 图3: 长度分布（整体 + 按 clarity_label） ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
axes[0, 0].hist(train["q_len"], bins=40, color="#4C72B0", alpha=0.8)
axes[0, 0].set_title("Question length (words) - Train")
axes[0, 0].set_xlabel("Words"); axes[0, 0].set_ylabel("Count")
axes[0, 1].hist(train["a_len"], bins=50, color="#DD8452", alpha=0.8)
axes[0, 1].set_title("Answer length (words) - Train")
axes[0, 1].set_xlabel("Words"); axes[0, 1].set_ylabel("Count")
sns.boxplot(data=train, x="label", y="a_len", order=LABELS, ax=axes[1, 0], showfliers=False, palette="Set2")
axes[1, 0].set_title("Answer length by clarity_label")
axes[1, 0].set_xlabel(""); axes[1, 0].set_ylabel("Words")
axes[1, 0].tick_params(axis="x", rotation=12)
sns.boxplot(data=train, x="label", y="q_len", order=LABELS, ax=axes[1, 1], showfliers=False, palette="Set2")
axes[1, 1].set_title("Question length by clarity_label")
axes[1, 1].set_xlabel(""); axes[1, 1].set_ylabel("Words")
axes[1, 1].tick_params(axis="x", rotation=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG, "fig3_length_dist.png"), dpi=150)
plt.close()

# ---------- 图4: president / title 分布 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
pc = train["president"].value_counts()
bars = axes[0].bar(pc.index, pc.values, color="#8172B3")
for b, v in zip(bars, pc.values):
    axes[0].text(b.get_x() + b.get_width() / 2, v + 15, str(int(v)), ha="center", fontsize=8)
axes[0].set_title("Train samples per president")
axes[0].tick_params(axis="x", rotation=15)
tc = train["title"].value_counts().head(10)[::-1]
axes[1].barh(tc.index, tc.values, color="#64B5CD")
axes[1].set_title("Top-10 interview titles (train)")
axes[1].tick_params(axis="y", labelsize=7)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG, "fig4_president_dist.png"), dpi=150)
plt.close()

print(json.dumps(summary, ensure_ascii=False, indent=2))
