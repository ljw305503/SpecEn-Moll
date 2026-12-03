"""Feature-block ablation behind SI Table S2, under the nested-CV protocol.

The table compares textual descriptors, the spectral-clustering embedding and
their combination on the hold-out test set, using the same 10 x 5 repeated
stratified nested CV, the same inner grid search and the same nested-threshold
rule used for Table 1.

Blocks
    Textual   217 numeric RDKit descriptors
    Spectral  2 spectral coordinates (fitted on the outer-training part only,
              Nystrom projection for the outer-test part)
    Combined  219 dimensions, i.e. the model used in the main text

SpecEn-Moll is defined on the combined block only, exactly as in the article;
the textual and spectral columns of its row are reported as N/A.

Outputs (results/cv/):
    table_s3_feature_blocks.csv   Accuracy and AUC-ROC, mean +- SD over 10 repeats
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(1)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from specen_moll.cv_eval import (BASE_MODELS, GRIDS, SCALED_MODELS, balanced_threshold,
                                 load_data, make_estimator, metrics_at)
from specen_moll.features import FeatureBlock

OUT_DIR = os.path.join(BASE, "results", "cv")
BLOCKS = ["Textual", "Spectral", "Combined"]


class BlockView:
    """Model-ready matrices for one feature block, fitted on the training part."""

    def __init__(self, block: str):
        self.block = block
        self.fb = FeatureBlock(n_components=2)
        self.emb_scaler = StandardScaler()

    def fit(self, desc: np.ndarray) -> "BlockView":
        self.fb.fit(desc)
        if self.block == "Spectral":
            self.emb_scaler.fit(self.fb.spectral.transform(desc))
        return self

    def matrices(self, desc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scaled_text = self.fb.scaler.transform(desc)
        emb = self.fb.spectral.transform(desc)
        if self.block == "Textual":
            return desc, scaled_text
        if self.block == "Spectral":
            return emb, self.emb_scaler.transform(emb)
        return np.hstack([desc, emb]), np.hstack([scaled_text, emb])


def _matrix_for(name: str, raw: np.ndarray, scaled: np.ndarray) -> np.ndarray:
    return scaled if name in SCALED_MODELS else raw


def run_fold(desc, y, tr_idx, te_idx, block, seed):
    view = BlockView(block).fit(desc[tr_idx])
    raw_tr, scaled_tr = view.matrices(desc[tr_idx])
    raw_te, scaled_te = view.matrices(desc[te_idx])

    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    proba_te = np.zeros((len(te_idx), len(BASE_MODELS)))
    for j, name in enumerate(BASE_MODELS):
        search = GridSearchCV(make_estimator(name), GRIDS[name], cv=inner,
                              scoring="roc_auc", n_jobs=1, refit=True)
        search.fit(_matrix_for(name, raw_tr, scaled_tr), y[tr_idx])
        proba_te[:, j] = search.predict_proba(_matrix_for(name, raw_te, scaled_te))[:, 1]

    # nested thresholds from inner out-of-fold scores
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + 11)
    inner_oof = np.zeros((len(tr_idx), len(BASE_MODELS)))
    for a, b in skf.split(desc[tr_idx], y[tr_idx]):
        v = BlockView(block).fit(desc[tr_idx][a])
        tr_raw, tr_scaled = v.matrices(desc[tr_idx][a])
        va_raw, va_scaled = v.matrices(desc[tr_idx][b])
        for j, name in enumerate(BASE_MODELS):
            est = make_estimator(name).set_params(**{k: val[0] for k, val in GRIDS[name].items()})
            est.fit(_matrix_for(name, tr_raw, tr_scaled), y[tr_idx][a])
            inner_oof[b, j] = est.predict_proba(_matrix_for(name, va_raw, va_scaled))[:, 1]

    thr = {name: balanced_threshold(y[tr_idx], inner_oof[:, j])
           for j, name in enumerate(BASE_MODELS)}
    thr["Voting"] = balanced_threshold(y[tr_idx], (inner_oof >= 0.5).mean(axis=1))
    return te_idx, proba_te, thr


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = load_data()
    names = BASE_MODELS + ["Voting"]
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    splits = list(outer.split(data.desc, data.y))

    rows = []
    for block in BLOCKS:
        t0 = time.time()
        results = Parallel(n_jobs=-1, verbose=5)(
            delayed(run_fold)(data.desc, data.y, tr, te, block, 1000 + i)
            for i, (tr, te) in enumerate(splits)
        )
        n = len(data.y)
        oof = {k: np.zeros((10, n)) for k in names}
        thr_arr = {k: np.zeros((10, 5)) for k in names}
        for i, (te_idx, proba_te, thr) in enumerate(results):
            rep, fold = i // 5, i % 5
            for j, name in enumerate(BASE_MODELS):
                oof[name][rep, te_idx] = proba_te[:, j]
            oof["Voting"][rep, te_idx] = (proba_te >= 0.5).mean(axis=1)
            for name in names:
                thr_arr[name][rep, fold] = thr[name]

        for name in names:
            aucs, accs = [], []
            for rep in range(10):
                m = metrics_at(data.y, oof[name][rep], thr_arr[name][rep].mean())
                aucs.append(m["AUC"])
                accs.append(m["Accuracy"])
            aucs, accs = np.array(aucs), np.array(accs)
            rows.append({
                "Block": block, "Model": name,
                "Accuracy_mean": accs.mean(), "Accuracy_sd": accs.std(ddof=1),
                "AUC_mean": aucs.mean(), "AUC_sd": aucs.std(ddof=1),
                "Accuracy_bagged": metrics_at(data.y, oof[name].mean(axis=0), thr_arr[name].mean())["Accuracy"],
                "AUC_bagged": metrics_at(data.y, oof[name].mean(axis=0), thr_arr[name].mean())["AUC"],
            })
        print(f"[ablation] {block} done in {time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "table_s3_feature_blocks.csv"), index=False,
              encoding="utf-8-sig")
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
