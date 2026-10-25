#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Simple clinical-only baseline for OF vs FD classification.

使用 ct.xlsx 里的 age / sex / side / site 做 10 折交叉验证，
模型：标准化 + LogisticRegression(L2)。
输出：
  - oof_clinical.csv : 每个病人的临床概率
  - clinical_summary.json : 各项指标
"""

import os
import json
import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

# ====== 工具函数 ======

def evaluate_oof(y_true, p_pred, thr=None):
    """根据 OOF 概率计算各类指标，并返回字典."""
    y_true = np.asarray(y_true).astype(int)
    p_pred = np.asarray(p_pred).astype(float)

    # ROC AUC
    try:
        roc_auc = roc_auc_score(y_true, p_pred)
    except ValueError:
        roc_auc = np.nan

    # PR-AUC (FD = 1)
    try:
        pr_auc1 = average_precision_score(y_true, p_pred)
    except ValueError:
        pr_auc1 = np.nan

    # PR-AUC (OF = 0) —— 反标签
    try:
        pr_auc0 = average_precision_score(1 - y_true, 1.0 - p_pred)
    except ValueError:
        pr_auc0 = np.nan

    # Brier score
    brier = float(np.mean((p_pred - y_true) ** 2))

    # 如果没给阈值，就在 [0,1] 扫一圈找 F1 最大的点
    if thr is None:
        thr_grid = np.linspace(0.0, 1.0, 1001)
        best_f1, best_thr = -1.0, 0.5
        for t in thr_grid:
            y_hat = (p_pred >= t).astype(int)
            tp = np.sum((y_hat == 1) & (y_true == 1))
            fp = np.sum((y_hat == 1) & (y_true == 0))
            fn = np.sum((y_hat == 0) & (y_true == 1))

            prec = tp / (tp + fp + 1e-8)
            rec  = tp / (tp + fn + 1e-8)
            f1   = 2 * prec * rec / (prec + rec + 1e-8)
            if f1 > best_f1:
                best_f1, best_thr = f1, t
        thr = best_thr

    y_bin = (p_pred >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_bin, labels=[0, 1]).ravel()
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    sen = tp / (tp + fn + 1e-8)  # FD 召回
    spe = tn / (tn + fp + 1e-8)  # OF 特异度
    bacc = 0.5 * (sen + spe)

    prec = tp / (tp + fp + 1e-8)
    rec  = sen
    f1   = 2 * prec * rec / (prec + rec + 1e-8)

    metrics = {
        "ACC": float(acc),
        "BAcc": float(bacc),
        "F1": float(f1),
        "Sen": float(sen),
        "Spe": float(spe),
        "ROC_AUC": float(roc_auc),
        "PR_AUC1": float(pr_auc1),  # FD
        "PR_AUC0": float(pr_auc0),  # OF
        "Brier": float(brier),
        "thr": float(thr),
    }
    return metrics


def run_clinical_model(clinical_xlsx, output_dir, n_splits=10, repeat_seeds=(42,)):
    os.makedirs(output_dir, exist_ok=True)

    # === 1. 读入 clinical 表 ===
    df = pd.read_excel(clinical_xlsx)
    # 只保留我们关心的列
    cols = ["ct_name", "label", "age", "sex", "side", "site"]
    df = df[cols].copy()

    # 确认没有缺失
    if df.isnull().any().any():
        print("[clinical] WARNING: missing values detected, rows with NA will be dropped.")
        df = df.dropna(subset=["label", "age", "sex", "side", "site"])

    # ct_name 作为 patient_id
    df["patient_id"] = df["ct_name"].astype(str)

    print(f"[clinical] n_patients = {len(df)}, positive(FD) = {df['label'].sum()}/{len(df)}")

    # === 2. 构造特征：age + sex / side / site 的 one-hot ===
    feature_cols_raw = ["age", "sex", "side", "site"]
    feat_df = df[feature_cols_raw].copy()

    # one-hot 编码 categorical 列；保留所有 dummy（不 drop_first，反正特征不多）
    feat_df = pd.get_dummies(feat_df, columns=["sex", "side", "site"], drop_first=False)
    feature_cols = list(feat_df.columns)

    X_all = feat_df.values.astype(float)
    y_all = df["label"].values.astype(int)

    print(f"[clinical] feature dim = {X_all.shape[1]}, columns = {feature_cols}")

    # 用于保存 OOF 结果
    all_oof_rows = []

    # === 3. 多个 seed 的重复 CV（和 deep_radiomics_runner 风格类似） ===
    if isinstance(repeat_seeds, int):
        repeat_seeds = [repeat_seeds]

    for seed in repeat_seeds:
        print(f"[clinical] ===== seed={seed} =====")
        skf = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )

        oof_pred = np.zeros_like(y_all, dtype=float)

        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_all, y_all)):
            Xtr, Xva = X_all[tr_idx], X_all[va_idx]
            ytr, yva = y_all[tr_idx], y_all[va_idx]

            # 标准化（age + dummy 一起；其实主要影响 age）
            scaler = StandardScaler()
            Xtr_s = scaler.fit_transform(Xtr)
            Xva_s = scaler.transform(Xva)

            # LogisticRegression 作为临床模型
            clf = LogisticRegression(
                penalty="l2",
                C=1.0,
                solver="liblinear",
                max_iter=1000,
            )
            clf.fit(Xtr_s, ytr)

            p_va = clf.predict_proba(Xva_s)[:, 1]
            oof_pred[va_idx] = p_va

            print(f"[clinical] seed {seed}, fold {fold}: yva pos={yva.sum()}/{len(yva)}, "
                  f"p_va mean={p_va.mean():.3f}")

        # 计算当前 seed 的指标
        metrics_seed = evaluate_oof(y_all, oof_pred, thr=None)
        print(f"[clinical] seed {seed} metrics:")
        for k, v in metrics_seed.items():
            print(f"  {k} = {v:.3f}" if isinstance(v, float) else f"  {k} = {v}")

        # 保存当前 seed 的 OOF
        df_seed = df[["patient_id", "ct_name", "label"]].copy()
        df_seed["p_clinical"] = oof_pred
        df_seed["seed"] = seed
        all_oof_rows.append(df_seed)

    # === 4. 汇总所有 seed 的 OOF & 总体指标 ===
    df_oof_all = pd.concat(all_oof_rows, axis=0, ignore_index=True)
    oof_path = os.path.join(output_dir, "oof_clinical.csv")
    df_oof_all.to_csv(oof_path, index=False, encoding="utf-8-sig")
    print(f"[clinical] saved OOF predictions to {oof_path}")

    # 如果只有一个 seed，就直接用那一列；如果多个 seed，可以按病人均值再评估一次
    if len(repeat_seeds) == 1:
        metrics_all = evaluate_oof(
            df_oof_all["label"].values.astype(int),
            df_oof_all["p_clinical"].values.astype(float),
            thr=None,
        )
    else:
        df_mean = (
            df_oof_all.groupby("patient_id")
            .agg({"label": "first", "p_clinical": "mean"})
            .reset_index()
        )
        metrics_all = evaluate_oof(
            df_mean["label"].values.astype(int),
            df_mean["p_clinical"].values.astype(float),
            thr=None,
        )

    print("\n[clinical] === Overall OOF (all seeds) ===")
    for k, v in metrics_all.items():
        print(f"  {k} = {v:.3f}" if isinstance(v, float) else f"  {k} = {v}")

    # 保存 summary
    summary = {
        "params": {
            "n_splits": n_splits,
            "repeat_seeds": list(repeat_seeds),
            "feature_cols": feature_cols,
        },
        "overall_OOF": metrics_all,
    }
    summary_path = os.path.join(output_dir, "clinical_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[clinical] saved summary to {summary_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clinical_xlsx", type=str, required=True,
        help="Path to ct.xlsx with clinical info."
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Directory to save OOF and summary."
    )
    parser.add_argument(
        "--n_splits", type=int, default=10,
        help="Number of CV folds."
    )
    parser.add_argument(
        "--repeat_seeds", type=int, nargs="+", default=[42],
        help="Random seeds for repeated CV, e.g. --repeat_seeds 0 1 2."
    )
    args = parser.parse_args()

    run_clinical_model(
        clinical_xlsx=args.clinical_xlsx,
        output_dir=args.output_dir,
        n_splits=args.n_splits,
        repeat_seeds=args.repeat_seeds,
    )


if __name__ == "__main__":
    main()
