# -*- coding: utf-8 -*-
"""Out-of-fold performance stratified by applicability-domain similarity.

Purpose
-------
Empirically verify that the Tanimoto similarity flag used for the applicability
domain actually tracks prediction reliability: compounds flagged as out-of-domain
should have near-random AUC, while in-domain compounds retain predictive value.

Input  : results/cv/oof_scores_bagged.csv  (260 rows, SMILES + y_true + 7 model scores)
Output : results/cv/ad_reliability.csv    (one row per cutoff/threshold setting)
Results are reported at the canonical AD cutoff (5th percentile of training LOO
nearest-neighbour similarity = 0.186) and at two higher cutoffs as robustness checks.

Run: python -m specen_moll.ad_reliability
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from sklearn.metrics import accuracy_score, roc_auc_score

warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CV_DIR = os.path.join(BASE, "results", "cv")
IN = os.path.join(CV_DIR, "oof_scores_bagged.csv")
OUT = os.path.join(CV_DIR, "ad_reliability.csv")
MODELS = ["RF", "SVM", "XGB", "LR", "KNN", "Voting", "SpecEn-Moll"]
CANONICAL_CUT = 0.1862   # 5th pct of training LOO nearest-neighbour similarity
THRESHOLDS = {"RF": 0.490484, "SVM": 0.437106, "XGB": 0.466866, "LR": 0.44419,
              "KNN": 0.58, "Voting": 0.504, "SpecEn-Moll": 0.75}


def _morgan(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def main():
    df = pd.read_csv(IN)
    fps = [_morgan(s) for s in df.SMILES]
    # drop the handful of rows whose SMILES fail to parse
    keep = [i for i, f in enumerate(fps) if f is not None]
    df = df.iloc[keep].reset_index(drop=True)
    fps = [fps[i] for i in keep]

    # leave-one-out nearest-neighbour similarity for every row
    loo = np.array([max(DataStructs.BulkTanimotoSimilarity(f, [g for j, g in enumerate(fps) if j != i]))
                    for i, f in enumerate(fps)])
    df["sim"] = loo

    rows = []
    for cut in [CANONICAL_CUT, 0.25, 0.30]:
        for m in MODELS:
            thr = THRESHOLDS[m]
            in_df = df[df.sim >= cut]
            out_df = df[df.sim < cut]
            for tag, sub in (("in_domain", in_df), ("out_domain", out_df)):
                auc = np.nan
                acc = np.nan
                if len(sub) > 1 and sub.y_true.nunique() > 1:
                    auc = roc_auc_score(sub.y_true, sub[m])
                    acc = accuracy_score(sub.y_true, (sub[m] >= thr).astype(int))
                rows.append({
                    "cutoff": cut,
                    "group": tag,
                    "model": m,
                    "n": len(sub),
                    "auc": round(auc, 3) if not np.isnan(auc) else None,
                    "accuracy": round(acc, 3) if not np.isnan(acc) else None,
                })
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    # concise console summary focusing on SpecEn-Moll
    print(out[out.model == "SpecEn-Moll"].to_string(index=False))


if __name__ == "__main__":
    main()
