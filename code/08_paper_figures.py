# -*- coding: utf-8 -*-
"""Step 8: 生成期末论文所需图表（数据效率学习曲线、主任务对比、迁移对比、流程示意图）。"""
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from common import BASE

RESULTS = os.path.join(BASE, "results")
FIG = os.path.join(BASE, "figures")
OUT = os.path.join(BASE, "paper_figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams["axes.unicode_minus"] = False

# ---------- 1. 数据效率学习曲线（三模型） ----------
runs = pd.read_csv(os.path.join(RESULTS, "data_efficiency_runs.csv"), encoding="utf-8")
roberta = json.load(open(os.path.join(RESULTS, "data_efficiency_roberta_results.json"), encoding="utf-8"))

fracs = [0.0, 0.10, 0.30, 1.00]
frac_keys = ["0%", "10%", "30%", "100%"]
x = np.arange(len(fracs))
models = [
    ("tfidf_lr", "TF-IDF + LR", "#4C72B0"),
    ("st_lr", "MiniLM + LR", "#DD8452"),
    ("roberta_ft", "DistilRoBERTa FT", "#55A868"),
]


def stat(model, frac, col):
    if model == "roberta_ft":
        vals = [r["row"][col] for r in roberta["runs"] if abs(r["row"]["fraction"] - frac) < 1e-9]
        if not vals:
            return None, None
        return float(np.mean(vals)), 0.0
    sub = runs[(runs["model"] == model) & (np.isclose(runs["fraction"], frac))][col]
    if len(sub) == 0:
        return None, None
    return float(sub.mean()), float(sub.std(ddof=0))


fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
for key, name, color in models:
    xs, f1m, f1s, accm, accs = [], [], [], [], []
    for i, f in enumerate(fracs):
        m, s = stat(key, f, "macro_f1")
        if m is None:
            continue
        xs.append(i)
        f1m.append(m)
        f1s.append(s)
        m2, s2 = stat(key, f, "accuracy")
        accm.append(m2)
        accs.append(s2)
    axes[0].errorbar(xs, f1m, yerr=f1s, marker="o", capsize=4, lw=2, color=color, label=name)
    axes[1].errorbar(xs, accm, yerr=accs, marker="o", capsize=4, lw=2, color=color, label=name)
for ax, ylabel in [(axes[0], "Macro-F1"), (axes[1], "Accuracy")]:
    ax.set_xticks(x)
    ax.set_xticklabels(["0%\n(zero-shot)", "10%", "30%", "100%"])
    ax.set_xlabel("Fraction of labeled QNLI training data")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs. labeled data fraction")
    ax.grid(alpha=0.3, linestyle="--")
    ax.set_ylim(0.15, 0.95)
    ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_data_efficiency.png"))
plt.close()

# ---------- 2. QEvasion 主任务模型对比 ----------
metrics = {
    "Majority": json.load(open(os.path.join(RESULTS, "metrics_majority.json"), encoding="utf-8")),
    "TF-IDF+LR": json.load(open(os.path.join(RESULTS, "metrics_tfidf_lr_uni_bi_balanced.json"), encoding="utf-8")),
    "MiniLM+LR": json.load(open(os.path.join(RESULTS, "metrics_pretrained_st_lr.json"), encoding="utf-8")),
    "RoBERTa-FT": json.load(open(os.path.join(RESULTS, "metrics_pretrained_roberta_ft.json"), encoding="utf-8")),
    "RoBERTa-FT+": json.load(open(os.path.join(RESULTS, "metrics_pretrained_roberta_ft_improved.json"), encoding="utf-8")),
}
names = list(metrics.keys())
acc = [metrics[n]["accuracy"] for n in names]
f1 = [metrics[n]["macro_f1"] for n in names]
xx = np.arange(len(names))
w = 0.36
fig, ax = plt.subplots(figsize=(8.2, 4.0), dpi=200)
b1 = ax.bar(xx - w / 2, acc, w, label="Accuracy", color="#4C72B0")
b2 = ax.bar(xx + w / 2, f1, w, label="Macro-F1", color="#DD8452")
for bars in (b1, b2):
    for b in bars:
        ax.annotate(f"{b.get_height():.3f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(xx)
ax.set_xticklabels(names)
ax.set_ylabel("Score")
ax.set_title("QEvasion test set: Accuracy vs Macro-F1")
ax.set_ylim(0, 0.82)
ax.grid(axis="y", alpha=0.3, linestyle="--")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_main_results.png"))
plt.close()

# ---------- 3. 跨场景迁移结果对比 ----------
tr = {
    "Direct transfer": json.load(open(os.path.join(RESULTS, "metrics_transfer_direct.json"), encoding="utf-8")),
    "TF-IDF retrain": json.load(open(os.path.join(RESULTS, "metrics_transfer_baseline.json"), encoding="utf-8")),
    "MiniLM retrain": json.load(open(os.path.join(RESULTS, "metrics_transfer_adapted.json"), encoding="utf-8")),
}
names = list(tr.keys())
acc = [tr[n]["accuracy"] for n in names]
f1 = [tr[n]["macro_f1"] for n in names]
xx = np.arange(len(names))
fig, ax = plt.subplots(figsize=(7.4, 3.8), dpi=200)
b1 = ax.bar(xx - w / 2, acc, w, label="Accuracy", color="#4C72B0")
b2 = ax.bar(xx + w / 2, f1, w, label="Macro-F1", color="#DD8452")
for bars in (b1, b2):
    for b in bars:
        ax.annotate(f"{b.get_height():.3f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(xx)
ax.set_xticklabels(names)
ax.set_ylabel("Score")
ax.set_title("QNLI transfer: zero-shot vs retraining")
ax.set_ylim(0, 0.88)
ax.grid(axis="y", alpha=0.3, linestyle="--")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_transfer.png"))
plt.close()

# ---------- 4. 流程示意图 ----------
fig, ax = plt.subplots(figsize=(11, 4.6), dpi=200)
ax.set_xlim(0, 11)
ax.set_ylim(0, 4.8)
ax.axis("off")

def box(x, y, w, h, text, fc, ec="#333333", fs=8.5, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                       linewidth=1.2, facecolor=fc, edgecolor=ec)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)

def arrow(x1, y1, x2, y2, color="#444444"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=12, linewidth=1.4, color=color))

box(0.1, 3.35, 2.0, 1.1, "QEvasion\n(question, interview_answer)\n3-class clarity", "#DCE9F7")
box(0.1, 0.75, 2.0, 1.1, "QNLI\n(text1 question, text2 sentence)\n2-class entailment", "#FBE5D6")
box(2.6, 2.05, 1.75, 1.1, "Unified adapter\ntext_a / text_b\nlabel / group", "#E8F3E8", bold=True)
arrow(2.1, 3.9, 2.6, 2.85)
arrow(2.1, 1.3, 2.6, 2.35)

box(4.75, 3.35, 2.05, 1.1, "Baselines\nMajority / TF-IDF+LR\nMiniLM+LR / DistilRoBERTa", "#F0EAF7")
box(4.75, 1.85, 2.05, 1.1, "Evaluation\nAccuracy, Macro-F1\nper-class P/R/F1, CM", "#FFF2CC")
box(4.75, 0.35, 2.05, 1.1, "Data-efficiency extension\n10% / 30% / 100% QNLI\n3 seeds (42/43/44)", "#FCE4EC")
arrow(4.35, 2.75, 4.75, 3.85)
arrow(4.35, 2.6, 4.75, 2.4)
arrow(4.35, 2.35, 4.75, 0.95)

box(7.35, 2.55, 1.55, 1.1, "Results &\ncomparison", "#E2F0D9")
box(7.35, 0.55, 1.55, 1.1, "Error analysis\n+ limitations", "#E2F0D9")
arrow(6.8, 3.9, 7.35, 3.1)
arrow(6.8, 2.4, 7.35, 2.95)
arrow(6.8, 0.9, 7.35, 1.1)

box(9.35, 1.45, 1.5, 1.3, "Research\nquestions\nRQ1/RQ2/RQ3", "#D9E1F2", bold=True)
arrow(8.9, 3.0, 9.35, 2.45)
arrow(8.9, 1.1, 9.35, 1.85)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_framework.png"))
plt.close()

# ---------- 5. 复制已有图 ----------
shutil.copyfile(os.path.join(FIG, "fig1_clarity_dist.png"), os.path.join(OUT, "fig_qevasion_dist.png"))
shutil.copyfile(os.path.join(FIG, "fig4_president_dist.png"), os.path.join(OUT, "fig_source_groups.png"))
shutil.copyfile(os.path.join(FIG, "cm_transfer_adapted.png"), os.path.join(OUT, "fig_confusion_transfer.png"))

# 重绘最佳模型混淆矩阵（去掉原标题被裁剪的问题）
import seaborn as sns
cm = np.array(metrics["RoBERTa-FT+"]["confusion_matrix"])
cm_labels = metrics["RoBERTa-FT+"]["labels"]
plt.figure(figsize=(5.6, 4.6), dpi=200)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=cm_labels,
            yticklabels=cm_labels, cbar=False, annot_kws={"size": 11})
plt.xlabel("Predicted", fontsize=11)
plt.ylabel("Gold", fontsize=11)
plt.title("DistilRoBERTa (improved) confusion matrix", fontsize=11)
plt.xticks(rotation=15, ha="right", fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_confusion_best.png"))
plt.close()
print("figures written to", OUT)
