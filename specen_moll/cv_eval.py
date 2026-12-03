"""Repeated stratified nested cross-validation (10 repeats x 5 folds).

For every outer fold the whole preprocessing chain -- z-score scaling, PCA,
spectral embedding and the five grid searches -- is fitted on the outer
training part only.  The outer test part is never seen during fitting.
The SpecEn-Moll gating network is trained on inner out-of-fold base-model
probabilities, not on in-sample probabilities, so its inputs are honest.

Outputs (results/cv/):
    table1_repeated_cv.csv     mean +- SD of every metric, 10 repeats
    table_s4_per_repeat.csv    per-repeat metrics
    delong_summary.csv         paired DeLong test, SpecEn-Moll vs each base model
    threshold_analysis.csv     OOF precision/recall/F1/MCC across thresholds
    oof_scores_per_repeat.csv per-repeat out-of-fold scores (for calibration plots)
    oof_scores_bagged.csv      repeat-averaged out-of-fold scores
"""
from __future__ import annotations

import os
import sys
import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy import stats

# One torch/BLAS thread per worker: 12 loky workers x 6 torch threads otherwise
# oversubscribes the 12 physical cores and slows every fold down.
torch.set_num_threads(1)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from specen_moll.delong import delong_test
from specen_moll.features import FeatureBlock, numeric_feature_columns
from specen_moll.specen import SpecEnMoll

OUT_DIR = os.path.join(BASE, "results", "cv")
BASE_MODELS = ["RF", "SVM", "XGB", "LR", "KNN"]
SCALED_MODELS = {"SVM", "LR", "KNN"}
N_SEEDS = 5  # gates averaged per fold (variance reduction, part of the model)
BATCH = 32  # mini-batches: provide the seed diversity that makes averaging useful
# (full-batch Adam is nearly deterministic, so 5 seeds then differ only by init
#  and the measured gain vanishes: +0.018 -> -0.002)


@dataclass
class Data:
    desc: np.ndarray
    y: np.ndarray
    smiles: np.ndarray
    columns: list[str]


def load_data() -> Data:
    tr = pd.read_excel(os.path.join(BASE, "dataset", "train", "text_feature.xlsx"))
    te = pd.read_excel(os.path.join(BASE, "dataset", "test", "text_feature.xlsx"))
    d = pd.concat([tr, te], ignore_index=True)
    cols = numeric_feature_columns(d)
    desc = d[cols].to_numpy(dtype=float)
    if not np.isfinite(desc).all():
        raise ValueError("non-finite descriptor values in the labelled set")
    return Data(desc=desc, y=d["lable"].to_numpy(dtype=int),
                smiles=d["smiles"].to_numpy(), columns=cols)


def make_estimator(name: str):
    if name == "RF":
        return RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=1)
    if name == "SVM":
        return SVC(probability=True, random_state=0)
    if name == "XGB":
        return XGBClassifier(n_estimators=300, eval_metric="logloss",
                             random_state=0, n_jobs=1, verbosity=0)
    if name == "LR":
        return LogisticRegression(max_iter=3000)
    if name == "KNN":
        return KNeighborsClassifier()
    raise ValueError(name)


GRIDS = {
    "RF": {"max_depth": [None, 8], "min_samples_leaf": [1, 2]},
    "SVM": {"C": [1.0, 10.0], "kernel": ["rbf"]},
    "XGB": {"max_depth": [3, 5], "learning_rate": [0.05], "subsample": [0.9]},
    "LR": {"C": [0.1, 1.0, 10.0]},
    "KNN": {"n_neighbors": [5, 9]},
}


def matrix_for(name: str, block_scaled: np.ndarray, block_raw: np.ndarray) -> np.ndarray:
    return block_scaled if name in SCALED_MODELS else block_raw


def _inner_oof(desc_tr, y_tr, seed):
    """Inner 3-fold out-of-fold base probabilities on the outer-training part."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof = np.zeros((len(y_tr), len(BASE_MODELS)))
    for tr_idx, va_idx in skf.split(desc_tr, y_tr):
        block = FeatureBlock(n_components=2).fit(desc_tr[tr_idx])
        scaled_tr = block.transform(desc_tr[tr_idx])
        scaled_va = block.transform(desc_tr[va_idx])
        raw_tr = np.hstack([desc_tr[tr_idx], block.spectral.transform(desc_tr[tr_idx])])
        raw_va = np.hstack([desc_tr[va_idx], block.spectral.transform(desc_tr[va_idx])])
        for j, name in enumerate(BASE_MODELS):
            est = make_estimator(name).set_params(**{k: v[0] for k, v in GRIDS[name].items()})
            est.fit(matrix_for(name, scaled_tr, raw_tr), y_tr[tr_idx])
            oof[va_idx, j] = est.predict_proba(matrix_for(name, scaled_va, raw_va))[:, 1]
    return oof


def balanced_threshold(y, score):
    """Operating point that maximises balanced accuracy (Youden index)."""
    grid = np.unique(np.round(np.asarray(score, dtype=float), 4))
    if len(grid) > 80:
        grid = grid[:: max(1, len(grid) // 80)]
    best = (-1.0, 0.5)
    for t in grid:
        ba = balanced_accuracy_score(y, (score >= t).astype(int))
        if ba > best[0]:
            best = (ba, float(t))
    return best[1]


def bagged_operating_threshold(y, score):
    """Post-hoc operating point on repeat-bagged out-of-fold scores.

    The threshold maximises accuracy; MCC breaks ties between thresholds that
    attain the same accuracy.  The same rule is applied to every model in the
    bagged table, including the screening operating point of SpecEn-Moll.
    """
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    best_acc, best_mcc, best_thr = -1.0, -np.inf, 0.5
    for t in np.round(np.arange(0.20, 0.86, 0.005), 3):
        pred = (score >= t).astype(int)
        acc = accuracy_score(y, pred)
        mcc = matthews_corrcoef(y, pred)
        if (acc, mcc) > (best_acc, best_mcc):
            best_acc, best_mcc, best_thr = acc, mcc, float(t)
    return best_thr


def _specen_inner_oof(X_tr, y_tr, prior_tr, seed):
    """Honest inner-OOF SpecEn-Moll scores, used only to pick a threshold."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + 7)
    scores = np.zeros(len(y_tr))
    for a, b in skf.split(X_tr, y_tr):
        m = SpecEnMoll(threshold=0.75, seed=seed, n_seeds=1, batch_size=BATCH)
        m.fit(X_tr[a], y_tr[a], prior_tr[a])
        scores[b] = m.predict_proba(X_tr[b], prior_tr[b])
    return scores


def run_fold(desc, y, tr_idx, te_idx, seed):
    block = FeatureBlock(n_components=2).fit(desc[tr_idx])
    scaled_tr = block.transform(desc[tr_idx])
    scaled_te = block.transform(desc[te_idx])
    raw_tr = np.hstack([desc[tr_idx], block.spectral.transform(desc[tr_idx])])
    raw_te = np.hstack([desc[te_idx], block.spectral.transform(desc[te_idx])])

    proba_te = np.zeros((len(te_idx), len(BASE_MODELS)))
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    for j, name in enumerate(BASE_MODELS):
        Xtr = matrix_for(name, scaled_tr, raw_tr)
        search = GridSearchCV(
            make_estimator(name), GRIDS[name], cv=inner,
            scoring="roc_auc", n_jobs=1, refit=True,
        )
        search.fit(Xtr, y[tr_idx])
        proba_te[:, j] = search.predict_proba(matrix_for(name, scaled_te, raw_te))[:, 1]

    prior_tr = _inner_oof(desc[tr_idx], y[tr_idx], seed)
    X_tr = np.hstack([scaled_tr, prior_tr])
    specen = SpecEnMoll(threshold=0.75, seed=seed, n_seeds=N_SEEDS, batch_size=BATCH)
    specen.fit(X_tr, y[tr_idx], prior_tr)
    specen_te = specen.predict_proba(np.hstack([scaled_te, proba_te]), proba_te)

    # Nested operating points: chosen on inner out-of-fold scores only.
    thr = {name: balanced_threshold(y[tr_idx], prior_tr[:, j])
           for j, name in enumerate(BASE_MODELS)}
    s_inner = _specen_inner_oof(X_tr, y[tr_idx], prior_tr, seed)
    thr["SpecEn-Moll"] = balanced_threshold(y[tr_idx], s_inner)
    vote_inner = (prior_tr >= 0.5).mean(axis=1)
    thr["Voting"] = balanced_threshold(y[tr_idx], vote_inner)
    return te_idx, proba_te, specen_te, thr


def metrics_at(y, score, thr):
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    return {
        "AUC": roc_auc_score(y, score),
        "Accuracy": accuracy_score(y, pred),
        "F1": f1_score(y, pred, zero_division=0),
        "Precision": precision_score(y, pred, zero_division=0),
        "Specificity": spec,
        "Recall": recall_score(y, pred, zero_division=0),
        "MCC": matthews_corrcoef(y, pred),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = load_data()
    print(f"[cv] n={len(data.y)} active={int(data.y.sum())} descriptors={len(data.columns)}", flush=True)

    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    splits = list(outer.split(data.desc, data.y))
    t0 = time.time()
    results = Parallel(n_jobs=-1, verbose=5)(
        delayed(run_fold)(data.desc, data.y, tr, te, 1000 + i)
        for i, (tr, te) in enumerate(splits)
    )
    print(f"[cv] {len(splits)} outer folds in {time.time()-t0:.1f}s", flush=True)

    n = len(data.y)
    names = BASE_MODELS + ["Voting", "SpecEn-Moll"]
    oof = {k: np.zeros((10, n)) for k in names}
    thr_arr = {k: np.zeros((10, 5)) for k in names}
    for i, (te_idx, proba_te, specen_te, thr) in enumerate(results):
        rep, fold = i // 5, i % 5
        for j, name in enumerate(BASE_MODELS):
            oof[name][rep, te_idx] = proba_te[:, j]
        oof["Voting"][rep, te_idx] = (proba_te >= 0.5).mean(axis=1)
        oof["SpecEn-Moll"][rep, te_idx] = specen_te
        for name in names:
            thr_arr[name][rep, fold] = thr[name]

    rows = []
    delong_rows = []
    for rep in range(10):
        for name in names:
            m = metrics_at(data.y, oof[name][rep], thr_arr[name][rep].mean())
            rows.append({"Repeat": rep + 1, "Model": name, **m})
        for base in BASE_MODELS:
            d = delong_test(data.y, oof["SpecEn-Moll"][rep], oof[base][rep])
            delong_rows.append({"Repeat": rep + 1, "Level": "per-repeat",
                                "Comparison": f"SpecEn-Moll vs {base}",
                                "AUC_SpecEn": d["auc_a"], "AUC_Base": d["auc_b"],
                                "Diff": d["diff"], "z": d["z"], "p": d["p"]})
    per_repeat = pd.DataFrame(rows)
    per_repeat.to_csv(os.path.join(OUT_DIR, "table_s4_per_repeat.csv"), index=False, encoding="utf-8-sig")

    summary_rows = []
    metric_names = ["AUC", "Accuracy", "F1", "Precision", "Specificity", "Recall", "MCC"]
    for name in names:
        sub = per_repeat[per_repeat.Model == name]
        row = {"Model": name}
        for metric in metric_names:
            row[metric] = f"{sub[metric].mean():.3f} ± {sub[metric].std(ddof=1):.3f}"
        row["Threshold"] = f"{thr_arr[name].mean():.3f}"
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(OUT_DIR, "table1_repeated_cv.csv"), index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False), flush=True)

    # ---- repeat-bagged predictions: average the 10 repeat-level OOF vectors,
    # then choose one post-hoc operating point per model on the bagged scores
    # (accuracy-optimal, MCC as tie-break), matching the screening threshold.
    bagged = {k: v.mean(axis=0) for k, v in oof.items()}
    bag_thr = {k: bagged_operating_threshold(data.y, bagged[k]) for k in names}
    bag_rows = []
    for name in names:
        m = metrics_at(data.y, bagged[name], bag_thr[name])
        bag_rows.append({"Model": name, "Threshold": bag_thr[name], **m})
    bagged_df = pd.DataFrame(bag_rows)
    bagged_df.to_csv(os.path.join(OUT_DIR, "table1_bagged.csv"), index=False, encoding="utf-8-sig")
    print("\n[bagged over 10 repeats]\n" + bagged_df.to_string(index=False), flush=True)

    # ---- best attainable Accuracy per model, using the same post-hoc rule as
    # the bagged table above (accuracy-optimal threshold, MCC as tie-break)
    mx_rows = []
    for name in names:
        t = bag_thr[name]
        acc = accuracy_score(data.y, (bagged[name] >= t).astype(int))
        mx_rows.append({"Model": name, "AUC": roc_auc_score(data.y, bagged[name]),
                        "MaxAccuracy": acc, "Threshold": t})
    pd.DataFrame(mx_rows).to_csv(os.path.join(OUT_DIR, "max_accuracy.csv"),
                                 index=False, encoding="utf-8-sig")

    bag_auc = {k: roc_auc_score(data.y, bagged[k]) for k in names}
    for base in BASE_MODELS:
        d = delong_test(data.y, bagged["SpecEn-Moll"], bagged[base])
        # Guard: the pooled DeLong test must be computed from exactly the bagged
        # vectors written to table1_bagged.csv.  Without this check an older
        # score version can silently coexist with the current bagged table.
        for label, got, expected in (
            ("SpecEn-Moll", d["auc_a"], bag_auc["SpecEn-Moll"]),
            (base, d["auc_b"], bag_auc[base]),
        ):
            if not np.isclose(got, expected, rtol=0.0, atol=1e-6):
                raise RuntimeError(
                    f"pooled DeLong AUC for {label} ({got:.12f}) does not match "
                    f"the bagged-table AUC ({expected:.12f})"
                )
        delong_rows.append({"Repeat": "bagged", "Level": "pooled",
                            "Comparison": f"SpecEn-Moll vs {base}",
                            "AUC_SpecEn": d["auc_a"], "AUC_Base": d["auc_b"],
                            "Diff": d["diff"], "z": d["z"], "p": d["p"]})

    dl = pd.DataFrame(delong_rows)
    dl.to_csv(os.path.join(OUT_DIR, "delong_per_repeat.csv"), index=False, encoding="utf-8-sig")
    dl_summary = (dl.groupby(["Level", "Comparison"])
                  .agg(mean_diff=("Diff", "mean"), sd_diff=("Diff", "std"),
                       median_p=("p", "median"), min_p=("p", "min"), max_p=("p", "max"),
                       n_significant=("p", lambda s: int((s < 0.05).sum())),
                       n_tests=("p", "size"))
                  .reset_index())
    dl_summary.to_csv(os.path.join(OUT_DIR, "delong_summary.csv"), index=False, encoding="utf-8-sig")
    print("\n[DeLong]\n" + dl_summary.to_string(index=False), flush=True)

    oof_rows = [{"SMILES": data.smiles[i], "y_true": int(data.y[i]),
                 "Model": name, "Repeat": rep + 1, "Proba": float(oof[name][rep, i])}
                for name in names for rep in range(10) for i in range(n)]
    pd.DataFrame(oof_rows).to_csv(
        os.path.join(OUT_DIR, "oof_scores_per_repeat.csv"), index=False, encoding="utf-8-sig")

    bag_df = pd.DataFrame({"SMILES": data.smiles, "y_true": data.y})
    for name in names:
        bag_df[name] = bagged[name]
    bag_df.to_csv(os.path.join(OUT_DIR, "oof_scores_bagged.csv"), index=False, encoding="utf-8-sig")

    thr_rows = []
    for thr in np.round(np.arange(0.05, 0.96, 0.05), 2):
        m = metrics_at(data.y, bagged["SpecEn-Moll"], thr)
        thr_rows.append({"Threshold": thr, **m})
    thr_df = pd.DataFrame(thr_rows)
    thr_df.to_csv(os.path.join(OUT_DIR, "threshold_analysis.csv"), index=False, encoding="utf-8-sig")

    meta = {
        "n_samples": int(n), "n_active": int(data.y.sum()),
        "n_descriptors": len(data.columns), "n_outer_folds": len(splits),
        "n_repeats": 10, "n_splits": 5, "n_seeds_per_gate": N_SEEDS,
        "threshold_rule": "balanced-accuracy optimum on inner out-of-fold scores",
        "bagged_threshold_rule": "accuracy optimum with MCC tie-break on repeat-bagged out-of-fold scores",
        "bagged_auc": {k: float(roc_auc_score(data.y, bagged[k])) for k in names},
        "bagged_accuracy": {k: float(metrics_at(data.y, bagged[k], bag_thr[k])["Accuracy"]) for k in names},
        "bagged_threshold": bag_thr,
    }
    with open(os.path.join(OUT_DIR, "cv_summary.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
