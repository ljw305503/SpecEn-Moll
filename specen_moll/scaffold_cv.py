"""Repeated Murcko-scaffold-grouped cross-validation.

Compounds sharing a Bemis-Murcko scaffold stay in the same fold, so no test
compound is a close analogue of a training compound at the scaffold level.
Five independent seeded partitions are used instead of a single GroupKFold,
because one 5-fold partition of 260 compounds is far too noisy to rank seven
models.  Reported numbers are (i) the mean over repeats and (ii) the
repeat-bagged prediction, which is the deployed model.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from specen_moll.cv_eval import BASE_MODELS, load_data, metrics_at, run_fold
from specen_moll.delong import delong_test

RDLogger.DisableLog("rdApp.*")
OUT = os.path.join(BASE, "results", "cv")
N_REPEATS = 5
N_SPLITS = 5


def scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def seeded_group_folds(groups: np.ndarray, n_splits: int, seed: int):
    """Balanced scaffold folds under a seeded permutation of the scaffold list."""
    uniq, counts = np.unique(groups, return_counts=True)
    rng = np.random.RandomState(seed)
    order = np.argsort(-counts + rng.uniform(0, 1e-3, len(counts)))
    sizes = np.zeros(n_splits)
    assign: dict[str, int] = {}
    for idx in order:
        jitter = rng.uniform(0, 1e-6, n_splits)
        f = int(np.argmin(sizes + jitter))
        assign[uniq[idx]] = f
        sizes[f] += counts[idx]
    fold_id = np.array([assign[g] for g in groups])
    return [(np.where(fold_id != f)[0], np.where(fold_id == f)[0]) for f in range(n_splits)]


def main():
    os.makedirs(OUT, exist_ok=True)
    data = load_data()
    groups = np.array([scaffold(s) for s in data.smiles])
    print(f"[scaffold] {len(set(groups))} unique scaffolds / {len(groups)} compounds", flush=True)

    splits, meta = [], []
    for r in range(N_REPEATS):
        for f, (tr, te) in enumerate(seeded_group_folds(groups, N_SPLITS, 7000 + r)):
            splits.append((tr, te))
            meta.append((r, f))

    results = Parallel(n_jobs=-1, verbose=5)(
        delayed(run_fold)(data.desc, data.y, tr, te, 9000 + i)
        for i, (tr, te) in enumerate(splits)
    )

    n = len(data.y)
    names = BASE_MODELS + ["Voting", "SpecEn-Moll"]
    oof = {k: np.zeros((N_REPEATS, n)) for k in names}
    thr = {k: np.zeros((N_REPEATS, N_SPLITS)) for k in names}
    for (rep, fold), (te_idx, proba_te, specen_te, t) in zip(meta, results):
        for j, name in enumerate(BASE_MODELS):
            oof[name][rep, te_idx] = proba_te[:, j]
        oof["Voting"][rep, te_idx] = (proba_te >= 0.5).mean(axis=1)
        oof["SpecEn-Moll"][rep, te_idx] = specen_te
        for name in names:
            thr[name][rep, fold] = t[name]

    rows = []
    for rep in range(N_REPEATS):
        for name in names:
            rows.append({"Repeat": rep + 1, "Model": name,
                         **metrics_at(data.y, oof[name][rep], thr[name][rep].mean())})
    per_repeat = pd.DataFrame(rows)
    per_repeat.to_csv(os.path.join(OUT, "scaffold_per_repeat.csv"), index=False, encoding="utf-8-sig")

    bagged = {k: v.mean(axis=0) for k, v in oof.items()}
    bag_thr = {k: float(thr[k].mean()) for k in names}
    out_rows = []
    for name in names:
        sub = per_repeat[per_repeat.Model == name]
        out_rows.append({
            "Model": name,
            "Threshold": bag_thr[name],
            **{m: f"{sub[m].mean():.3f} ± {sub[m].std(ddof=1):.3f}"
               for m in ["AUC", "Accuracy", "F1", "Precision", "Specificity", "Recall", "MCC"]},
            "AUC_bagged": metrics_at(data.y, bagged[name], bag_thr[name])["AUC"],
            "Accuracy_bagged": metrics_at(data.y, bagged[name], bag_thr[name])["Accuracy"],
        })
    df = pd.DataFrame(out_rows)
    df.to_csv(os.path.join(OUT, "scaffold_split.csv"), index=False, encoding="utf-8-sig")
    print(df.to_string(index=False), flush=True)

    dl_rows = []
    for rep in range(N_REPEATS):
        for base in BASE_MODELS:
            d = delong_test(data.y, oof["SpecEn-Moll"][rep], oof[base][rep])
            dl_rows.append({"Repeat": rep + 1, "Level": "per-repeat",
                            "Comparison": f"SpecEn-Moll vs {base}", "Diff": d["diff"],
                            "z": d["z"], "p": d["p"]})
    for base in BASE_MODELS:
        d = delong_test(data.y, bagged["SpecEn-Moll"], bagged[base])
        dl_rows.append({"Repeat": "bagged", "Level": "pooled",
                        "Comparison": f"SpecEn-Moll vs {base}", "Diff": d["diff"],
                        "z": d["z"], "p": d["p"]})
    pd.DataFrame(dl_rows).to_csv(os.path.join(OUT, "scaffold_delong.csv"),
                                 index=False, encoding="utf-8-sig")

    pd.DataFrame({"smiles": data.smiles, "scaffold": groups, "label": data.y}).to_csv(
        os.path.join(OUT, "scaffold_groups.csv"), index=False, encoding="utf-8-sig")
    print("\nDeLong (scaffold)\n" + pd.DataFrame(dl_rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
