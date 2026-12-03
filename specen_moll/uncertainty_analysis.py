# -*- coding: utf-8 -*-
"""Uncertainty-error analysis based on repeat-to-repeat variability.

The ten repeated nested CV runs give, for every compound, ten predicted
probabilities. Their standard deviation is used as an ensemble-internal
uncertainty estimate. If the estimate is meaningful, compounds with a large
spread across repeats should be classified less reliably than compounds on
which the repeats agree.

Input  : results/cv/oof_scores_per_repeat.csv  (model, repeat, proba per compound)
         results/cv/oof_scores_bagged.csv      (SMILES, y_true, bagged scores)
Output : results/cv/uncertainty_analysis.csv   (quartile table per model)
         results/cv/uncertainty_discrimination.csv (summary per model)

Run: python -m specen_moll.uncertainty_analysis
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CV_DIR = os.path.join(BASE, "results", "cv")
PER_REPEAT = os.path.join(CV_DIR, "oof_scores_per_repeat.csv")
BAGGED = os.path.join(CV_DIR, "oof_scores_bagged.csv")
OUT_BINS = os.path.join(CV_DIR, "uncertainty_analysis.csv")
OUT_SUM = os.path.join(CV_DIR, "uncertainty_discrimination.csv")

MODELS = ["RF", "SVM", "XGB", "LR", "KNN", "Voting", "SpecEn-Moll"]
THRESHOLDS = {"RF": 0.490484, "SVM": 0.437106, "XGB": 0.466866, "LR": 0.44419,
              "KNN": 0.58, "Voting": 0.504, "SpecEn-Moll": 0.75}


def main():
    bag = pd.read_csv(BAGGED)
    rep = pd.read_csv(PER_REPEAT)
    y = bag["y_true"].to_numpy(int)

    bin_rows, sum_rows = [], []
    for m in MODELS:
        sub = rep[rep.Model == m]
        mat = sub.pivot_table(index="SMILES", columns="Repeat", values="Proba")
        mat = mat.reindex(bag["SMILES"].to_numpy())
        sd = mat.std(axis=1, ddof=1).to_numpy()
        proba = bag[m].to_numpy(float)
        err = ((proba >= THRESHOLDS[m]).astype(int) != y).astype(int)

        q = np.quantile(sd, [0.25, 0.5, 0.75])
        edges = [-np.inf, q[0], q[1], q[2], np.inf]
        labels = ["Q1_low", "Q2", "Q3", "Q4_high"]
        idx = np.digitize(sd, q, right=True)
        for k, lab in enumerate(labels):
            mask = idx == k
            auc = roc_auc_score(y[mask], proba[mask]) if len(np.unique(y[mask])) > 1 else np.nan
            bin_rows.append({
                "model": m, "bin": lab, "n": int(mask.sum()),
                "sd_low": None if np.isneginf(edges[k]) else round(float(edges[k]), 4),
                "sd_high": None if np.isposinf(edges[k + 1]) else round(float(edges[k + 1]), 4),
                "mean_sd": round(float(sd[mask].mean()), 4),
                "error_rate": round(float(err[mask].mean()), 3),
                "auc": None if np.isnan(auc) else round(float(auc), 3),
            })

        rho, p = stats.spearmanr(sd, err)
        auc_sd = roc_auc_score(err, sd)
        low, high = sd <= q[0], sd > q[2]
        sum_rows.append({
            "model": m,
            "spearman_rho_sd_vs_error": round(float(rho), 3),
            "p_value": round(float(p), 4),
            "auc_sd_as_error_predictor": round(float(auc_sd), 3),
            "error_rate_lowest_quartile": round(float(err[low].mean()), 3),
            "error_rate_highest_quartile": round(float(err[high].mean()), 3),
            "n_low": int(low.sum()), "n_high": int(high.sum()),
        })

    pd.DataFrame(bin_rows).to_csv(OUT_BINS, index=False, encoding="utf-8-sig")
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_SUM, index=False, encoding="utf-8-sig")
    print(df_sum.to_string(index=False))
    print()
    print(pd.DataFrame(bin_rows).query("model == 'SpecEn-Moll'").to_string(index=False))


if __name__ == "__main__":
    main()
