# -*- coding: utf-8 -*-
"""公共工具：数据读取、标签映射、指标计算、结果保存、混淆矩阵作图"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

BASE = os.path.dirname(os.path.abspath(__file__))
LABELS = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
BIN_LABELS = ["Clear Reply", "Not Clear Reply"]  # 迁移任务的二分类标签


def load_processed(name):
    return pd.read_csv(os.path.join(BASE, "processed", name))


def evaluate(y_true, y_pred, labels):
    """返回规定格式的指标字典。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ids = list(range(len(labels)))
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=ids, average=None, zero_division=0)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=ids, average="macro", zero_division=0)
    per_class = {}
    for i, l in enumerate(labels):
        per_class[l] = {"precision": round(float(p[i]), 4),
                        "recall": round(float(r[i]), 4),
                        "f1": round(float(f1[i]), 4),
                        "support": int(sup[i])}
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_p": round(float(macro_p), 4),
        "macro_r": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": list(labels),
    }


def save_results(model_name, metrics, pred_df):
    out = os.path.join(BASE, "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"metrics_{model_name}.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    pred_df.to_csv(os.path.join(out, f"predictions_{model_name}.csv"), index=False, encoding="utf-8")
    return metrics


def plot_confusion(metrics, model_name, title=None):
    out = os.path.join(BASE, "figures")
    os.makedirs(out, exist_ok=True)
    labels = metrics["labels"]
    cm = np.array(metrics["confusion_matrix"])
    plt.figure(figsize=(5.2, 4.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels,
                yticklabels=labels, cbar=False)
    plt.xlabel("Predicted")
    plt.ylabel("Gold")
    plt.title(title or f"Confusion matrix - {model_name}")
    plt.xticks(rotation=15, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    path = os.path.join(out, f"cm_{model_name}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return path


if __name__ == "__main__":
    tr = load_processed("qevasion_train.csv")
    te = load_processed("qevasion_test.csv")
    print(tr.shape, te.shape)
