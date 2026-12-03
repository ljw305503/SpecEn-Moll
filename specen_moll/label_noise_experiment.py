# -*- coding: utf-8 -*-
"""Label-noise sensitivity experiment.

Injects random label noise into the OUTER TRAINING folds only
(the test fold always keeps the true label), then re-runs the full
10 x 5 nested CV.  Three noise levels: 5%, 10%, 15%.

Results go to results/cv/label_noise.csv with columns
noise_level, model, repeat, AUC, Accuracy, F1, Precision, Recall, MCC.

Run: python label_noise_experiment.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold

BASE = os.path.dirname(os.path.abspath(__file__))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from specen_moll.cv_eval import (  # reuse everything that does not need noise
    Data, load_data, make_estimator, GRIDS, matrix_for,
    _inner_oof, balanced_threshold, _specen_inner_oof, metrics_at,
    BASE_MODELS, SCALED_MODELS, N_SEEDS, BATCH,
)
from specen_moll.features import FeatureBlock
from specen_moll.specen import SpecEnMoll

OUT_DIR = os.path.join(BASE, "results", "cv")
os.makedirs(OUT_DIR, exist_ok=True)


def flip_labels(y, noise_level, seed):
    """Randomly flip a fraction of labels.  Stratified flip so the
    noise is applied independently to each class, preserving the
    overall active fraction on average.
    """
    rng = np.random.default_rng(seed)
    out = y.copy()
    for c in (0, 1):
        idx = np.where(y == c)[0]
        n_flip = int(round(len(idx) * noise_level))
        if n_flip == 0:
            continue
        sel = rng.choice(idx, size=n_flip, replace=False)
        out[sel] = 1 - c
    return out


def run_fold_noisy(desc, y_true, tr_idx, te_idx, seed, noise_level):
    """Same as cv_eval.run_fold but the outer training labels are flipped."""
    # inject noise into outer training labels only
    rng_seed = seed + 9997
    y_tr_noisy = flip_labels(y_true[tr_idx], noise_level, seed=rng_seed)

    block = FeatureBlock(n_components=2).fit(desc[tr_idx])
    scaled_tr = block.transform(desc[tr_idx])
    scaled_te = block.transform(desc[te_idx])
    raw_tr = np.hstack([desc[tr_idx], block.spectral.transform(desc[tr_idx])])
    raw_te = np.hstack([desc[te_idx], block.spectral.transform(desc[te_idx])])

    proba_te = np.zeros((len(te_idx), len(BASE_MODELS)))
    from sklearn.model_selection import StratifiedKFold
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    for j, name in enumerate(BASE_MODELS):
        Xtr = matrix_for(name, scaled_tr, raw_tr)
        from sklearn.model_selection import GridSearchCV
        search = GridSearchCV(
            make_estimator(name), GRIDS[name], cv=inner,
            scoring="roc_auc", n_jobs=1, refit=True,
        )
        search.fit(Xtr, y_tr_noisy)  # <-- NOISY training labels
        proba_te[:, j] = search.predict_proba(matrix_for(name, scaled_te, raw_te))[:, 1]

    prior_tr = _inner_oof(desc[tr_idx], y_tr_noisy, seed)  # noisy inner labels too
    X_tr = np.hstack([scaled_tr, prior_tr])
    specen = SpecEnMoll(threshold=0.75, seed=seed, n_seeds=N_SEEDS, batch_size=BATCH)
    specen.fit(X_tr, y_tr_noisy, prior_tr)  # noisy gate labels
    specen_te = specen.predict_proba(np.hstack([scaled_te, proba_te]), proba_te)

    thr = {name: balanced_threshold(y_tr_noisy, prior_tr[:, j])
           for j, name in enumerate(BASE_MODELS)}
    s_inner = _specen_inner_oof(X_tr, y_tr_noisy, prior_tr, seed)
    thr["SpecEn-Moll"] = balanced_threshold(y_tr_noisy, s_inner)
    vote_inner = (prior_tr >= 0.5).mean(axis=1)
    thr["Voting"] = balanced_threshold(y_tr_noisy, vote_inner)
    return te_idx, proba_te, specen_te, thr


def run_one_level(data, noise_level):
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    splits = list(outer.split(data.desc, data.y))
    t0 = time.time()
    print(f"[noise {noise_level:.0%}] starting {len(splits)} folds", flush=True)
    results = Parallel(n_jobs=-1, verbose=5)(
        delayed(run_fold_noisy)(data.desc, data.y, tr, te, 1000 + i, noise_level)
        for i, (tr, te) in enumerate(splits)
    )
    print(f"[noise {noise_level:.0%}] done in {time.time()-t0:.1f}s", flush=True)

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
    for rep in range(10):
        for name in names:
            m = metrics_at(data.y, oof[name][rep], thr_arr[name][rep].mean())
            rows.append({
                "noise_level": noise_level,
                "Repeat": rep + 1,
                "Model": name,
                **m,
            })
    return pd.DataFrame(rows)


def main():
    data = load_data()
    print(f"[noise] n={len(data.y)} active={int(data.y.sum())}", flush=True)

    all_rows = []
    for nl in [0.0, 0.05, 0.10, 0.15]:
        df = run_one_level(data, nl)
        all_rows.append(df)
        # print quick summary as we go
        bagged = {}
        for name in BASE_MODELS + ["Voting", "SpecEn-Moll"]:
            g = df[df.Model == name]
            bagged[name] = {
                "AUC_mean": g["AUC"].mean(), "AUC_sd": g["AUC"].std(ddof=1),
                "Acc_mean": g["Accuracy"].mean(), "MCC_mean": g["MCC"].mean(),
            }
        print(f"\n=== NOISE {nl:.0%} ===")
        for name, v in sorted(bagged.items(), key=lambda kv: -kv[1]["AUC_mean"]):
            print(f"  {name:12s}  AUC={v['AUC_mean']:.3f}±{v['AUC_sd']:.3f}  "
                  f"Acc={v['Acc_mean']:.3f}  MCC={v['MCC_mean']:.3f}")

    out = pd.concat(all_rows, ignore_index=True)
    out.to_csv(os.path.join(OUT_DIR, "label_noise.csv"),
               index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(out)} rows to label_noise.csv")


if __name__ == "__main__":
    main()
