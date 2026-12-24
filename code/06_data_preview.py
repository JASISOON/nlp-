# -*- coding: utf-8 -*-
"""数据读取与标签映射演示（用于报告截图）"""
import pandas as pd

train = pd.read_parquet("data/QEvasion/data/train-00000-of-00001.parquet")
test = pd.read_parquet("data/QEvasion/data/test-00000-of-00001.parquet")

print(">>> dataset = load_dataset('ailsntua/QEvasion')")
print("DatasetDict({")
print(f"    train: Dataset(columns={len(train.columns)}, num_rows={len(train)})")
print(f"    test : Dataset(columns={len(test.columns)}, num_rows={len(test)})")
print("})")
print()
print(">>> LABEL_MAP = {'Clear Reply': 'Clear Reply', 'Ambivalent': 'Ambivalent Reply',")
print("                   'Clear Non-Reply': 'Clear Non-Reply'}")
print(">>> train['label'].value_counts()")
vc_tr = train["clarity_label"].map({"Clear Reply": "Clear Reply", "Ambivalent": "Ambivalent Reply",
                                     "Clear Non-Reply": "Clear Non-Reply"}).value_counts()
for k, v in vc_tr.items():
    print(f"{k:<18s} {v:>5d}")
print(">>> test['label'].value_counts()")
vc_te = test["clarity_label"].map({"Clear Reply": "Clear Reply", "Ambivalent": "Ambivalent Reply",
                                    "Clear Non-Reply": "Clear Non-Reply"}).value_counts()
for k, v in vc_te.items():
    print(f"{k:<18s} {v:>5d}")
print()
print(">>> 缺失值检查: train =", int(train[['question', 'interview_answer', 'clarity_label']].isna().sum().sum()),
      ", test =", int(test[['question', 'interview_answer', 'clarity_label']].isna().sum().sum()))
print(">>> 空文本检查: train =", int((train['question'].str.strip() == '').sum() + (train['interview_answer'].str.strip() == '').sum()),
      ", test =", int((test['question'].str.strip() == '').sum() + (test['interview_answer'].str.strip() == '').sum()))
print(">>> train 重复 (question, answer) 样本数 =", int(train.duplicated(subset=['question', 'interview_answer']).sum()))
print(">>> 字段类型: question=str, interview_answer=str, clarity_label=str, evasion_label=str")
print(">>> 测试集缺少字段: title, date, president, gpt3.5_summary, gpt3.5_prediction, annotator_id")
