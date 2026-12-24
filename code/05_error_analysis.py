# -*- coding: utf-8 -*-
"""Step 5: 错误分析与分组分析
- 选出主任务 Macro-F1 最高的模型，输出其误判样本供人工归类
- 按回答长度、按采访/总统（通过 url 从训练集映射）比较准确率
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from common import BASE

MAIN_MODELS = ["majority", "tfidf_lr_uni", "tfidf_lr_uni_bi", "tfidf_lr_uni_bi_balanced",
               "pretrained_st_lr", "pretrained_roberta_ft", "pretrained_roberta_ft_improved"]

metrics = {}
for name in MAIN_MODELS:
    p = os.path.join(BASE, "results", f"metrics_{name}.json")
    if os.path.exists(p):
        metrics[name] = json.load(open(p, encoding="utf-8"))

best_name = max(metrics, key=lambda k: metrics[k]["macro_f1"])
print("best model:", best_name, metrics[best_name]["macro_f1"])

test = pd.read_csv(os.path.join(BASE, "processed", "qevasion_test.csv"))
pred = pd.read_csv(os.path.join(BASE, "results", f"predictions_{best_name}.csv"))
df = test.copy()
df["gold"] = df["label"]
df["pred"] = pred["pred"].values
df["correct"] = df["gold"] == df["pred"]
for c in ["prob_Clear Reply", "prob_Ambivalent Reply", "prob_Clear Non-Reply"]:
    if c in pred.columns:
        df[c] = pred[c].values

# 回答长度分组准确率
bins = [0, 100, 300, 600, 100000]
labels = ["<100", "100-300", "300-600", ">600"]
df["len_bucket"] = pd.cut(df["a_len"], bins=bins, labels=labels)
len_stats = df.groupby("len_bucket", observed=False)["correct"].agg(["count", "mean"]).round(4)
len_stats = len_stats.rename(columns={"mean": "accuracy"})
len_stats = len_stats.reset_index()
len_stats["len_bucket"] = len_stats["len_bucket"].astype(str)
print(len_stats)

# 总统分组：用训练集 url->president 映射（测试集缺少 president 字段）
train = pd.read_csv(os.path.join(BASE, "processed", "qevasion_train.csv"))
url2pres = train.dropna(subset=["url", "president"]).groupby("url")["president"].agg(
    lambda s: s.value_counts().idxmax()).to_dict()
df["president_mapped"] = df["url"].map(url2pres)
pres_stats = df.dropna(subset=["president_mapped"]).groupby("president_mapped")["correct"].agg(
    ["count", "mean"]).round(4).rename(columns={"mean": "accuracy"}).reset_index()
pres_stats["president_mapped"] = pres_stats["president_mapped"].astype(str)
print(pres_stats)
print("mapped test samples:", int(df["president_mapped"].notna().sum()), "/", len(df))

# 每类召回
per_class = df.groupby("gold")["correct"].agg(["count", "mean"]).round(4)

# 输出误判样本
errors = df[~df["correct"]].copy()
# 概率差距（最大类概率 - 真实类概率），用于排序
if "prob_Clear Reply" in errors.columns:
    prob_cols = {"Clear Reply": "prob_Clear Reply", "Ambivalent Reply": "prob_Ambivalent Reply",
                 "Clear Non-Reply": "prob_Clear Non-Reply"}
    errors = errors.copy().reset_index(drop=True)
    errors["gold_prob"] = [row[prob_cols[g]] for g, (_, row) in zip(errors["gold"], errors.iterrows())]
    errors["pred_prob"] = [row[prob_cols[p]] for p, (_, row) in zip(errors["pred"], errors.iterrows())]
    errors["margin"] = errors["gold_prob"] - errors["pred_prob"]
    errors = errors.sort_values("margin", ascending=False)

out = []
for i, (_, r) in enumerate(errors.head(12).iterrows(), 1):
    out.append({
        "rank": i, "index": int(r.get("index", i)),
        "question": str(r["question"])[:300],
        "answer_preview": " ".join(str(r["interview_answer"]).split())[:260],
        "answer_words": int(r["a_len"]),
        "gold": r["gold"], "pred": r["pred"],
        "prob_Clear Reply": float(r.get("prob_Clear Reply", np.nan)),
        "prob_Ambivalent Reply": float(r.get("prob_Ambivalent Reply", np.nan)),
        "prob_Clear Non-Reply": float(r.get("prob_Clear Non-Reply", np.nan)),
    })
with open(os.path.join(BASE, "results", "error_samples.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

extra = {
    "best_model": best_name,
    "total_test": int(len(df)),
    "errors": int((~df["correct"]).sum()),
    "error_rate": round(float((~df["correct"]).mean()), 4),
    "length_bucket_accuracy": len_stats.to_dict(orient="records"),
    "president_mapped_accuracy": pres_stats.to_dict(orient="records"),
    "president_mapped_n": int(df["president_mapped"].notna().sum()),
    "per_class_recall": {k: {"count": int(v["count"]), "recall": float(v["mean"])} for k, v in per_class.iterrows()},
}
with open(os.path.join(BASE, "results", "analysis_extra.json"), "w", encoding="utf-8") as f:
    json.dump(extra, f, ensure_ascii=False, indent=2)
print("saved error_samples.json, analysis_extra.json")
print(json.dumps(out[:3], ensure_ascii=False, indent=2)[:1500])
