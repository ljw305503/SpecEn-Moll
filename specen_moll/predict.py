"""Final fit and full re-prediction of the 8,872-compound screening library.

What changes relative to the original prediction_experiment.py
-------------------------------------------------------------
* descriptor-only feature block (the 13 LabelEncoder'd string columns are gone);
* spectral embedding fitted on the 260 labelled compounds and extended to the
  screening library with the Nystrom formula (no per-set refitting);
* SpecEn-Moll gating network trained on out-of-fold base probabilities;
* decision threshold 0.75 for SpecEn-Moll, 0.5 for the base models;
* majority vote is >= 3 of 5 (as stated in the manuscript, not >= 4);
* applicability domain = ECFP4 maximum Tanimoto to the 260 training compounds,
  cut at the 5th percentile of the training set's leave-one-out nearest-neighbour
  similarity (a data-driven AD boundary);
* Platt calibration of the SpecEn-Moll score fitted on out-of-fold predictions.

The scored library size is 8,872 throughout (`results/screening/prediction_summary.json`).

Outputs (results/screening/):
    prediction_revised.xlsx
    prediction_summary.json
    fifteen_compounds.csv
    applicability_domain.csv
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from specen_moll.cv_eval import BASE_MODELS, GRIDS, SCALED_MODELS, make_estimator, matrix_for
from specen_moll.features import FeatureBlock, numeric_feature_columns
from specen_moll.specen import SpecEnMoll

RDLogger.DisableLog("rdApp.*")
OUT_DIR = os.path.join(BASE, "results", "screening")
THRESHOLD = 0.75  # SpecEn-Moll decision threshold


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_labelled():
    tr = pd.read_excel(os.path.join(BASE, "dataset", "train", "text_feature.xlsx"))
    te = pd.read_excel(os.path.join(BASE, "dataset", "test", "text_feature.xlsx"))
    d = pd.concat([tr, te], ignore_index=True)
    return d, numeric_feature_columns(d)


def load_screening(cols):
    path = os.path.join(BASE, "dataset", "prediction", "prediction_text_feature.xlsx")
    df = pd.read_excel(path)
    keep = ["smiles", "Compound_CID", "Name", "InChIKey"] + cols
    missing = [c for c in keep if c not in df.columns]
    if missing:
        raise KeyError(f"screening descriptor table is missing {missing}")
    df = df[keep].dropna(subset=["smiles"] + cols).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# applicability domain
# --------------------------------------------------------------------------- #
def morgan(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def training_loo_similarity(train_smiles):
    fps = [morgan(s) for s in train_smiles]
    vals = []
    for i, f in enumerate(fps):
        sims = DataStructs.BulkTanimotoSimilarity(f, [g for j, g in enumerate(fps) if j != i])
        vals.append(max(sims))
    return np.asarray(vals)


def max_similarity_to_train(query_smiles, train_smiles):
    train_fps = [morgan(s) for s in train_smiles]
    out = np.zeros(len(query_smiles))
    for i, s in enumerate(query_smiles):
        f = morgan(s)
        if f is None:
            out[i] = 0.0
            continue
        out[i] = max(DataStructs.BulkTanimotoSimilarity(f, train_fps))
    return out


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
def fit_final_base(desc, y, seed=2024):
    block = FeatureBlock(n_components=2).fit(desc)
    scaled = block.transform(desc)
    raw = np.hstack([desc, block.spectral.transform(desc)])
    fitted, oof = {}, {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for name in BASE_MODELS:
        X = matrix_for(name, scaled, raw)
        search = GridSearchCV(make_estimator(name), GRIDS[name], cv=skf,
                              scoring="roc_auc", n_jobs=-1, refit=True)
        search.fit(X, y)
        fitted[name] = search
        # out-of-fold predictions (for the gating network and calibration)
        oof[name] = np.zeros(len(y))
        for tr_idx, va_idx in skf.split(X, y):
            est = make_estimator(name).set_params(**search.best_params_)
            est.fit(X[tr_idx], y[tr_idx])
            oof[name][va_idx] = est.predict_proba(X[va_idx])[:, 1]
        print(f"[base] {name}: best={search.best_params_} cv_auc={search.best_score_:.3f}", flush=True)
    return block, fitted, oof, scaled


def build_prior(prob_matrix):
    return np.asarray(prob_matrix, dtype=np.float32)


def platt_fit(scores, y):
    logit = np.log(np.clip(scores, 1e-6, 1 - 1e-6) /
                   np.clip(1 - scores, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    return LogisticRegression(C=1.0, max_iter=1000).fit(logit, y), logit


def platt_apply(model, scores):
    logit = np.log(np.clip(scores, 1e-6, 1 - 1e-6) /
                   np.clip(1 - scores, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    return model.predict_proba(logit)[:, 1]


def specen_oof_scores(Xg, prior, y, seed=2024):
    """Honest out-of-fold SpecEn-Moll scores.

    The gating network is refitted inside five folds so that the reported
    out-of-fold AUC is not the optimistic in-sample value.
    """
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr_idx, va_idx in skf.split(Xg, y):
        m = SpecEnMoll(threshold=THRESHOLD, seed=seed, n_seeds=5)
        m.fit(Xg[tr_idx], y[tr_idx], prior[tr_idx])
        oof[va_idx] = m.predict_proba(Xg[va_idx], prior[va_idx])
    return oof


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    labelled, cols = load_labelled()
    desc = labelled[cols].to_numpy(dtype=float)
    y = labelled["lable"].to_numpy(dtype=int)
    train_smiles = labelled["smiles"].tolist()

    ad = training_loo_similarity(train_smiles)
    ad_cut = float(np.percentile(ad, 5))
    print(f"[AD] training LOO NN similarity: median={np.median(ad):.3f} "
          f"5th pct={ad_cut:.3f}", flush=True)

    block, fitted, oof, scaled_desc = fit_final_base(desc, y)
    prior_oof = build_prior(np.column_stack([oof[n] for n in BASE_MODELS]))

    # gating network on out-of-fold inputs
    Xg = np.hstack([scaled_desc, prior_oof])
    specen = SpecEnMoll(threshold=THRESHOLD, seed=2024, n_seeds=5)
    specen.fit(Xg, y, prior_oof)
    specen_oof = specen_oof_scores(Xg, prior_oof, y)
    platt, _ = platt_fit(specen_oof, y)
    print(f"[SpecEn] honest OOF AUC={roc_auc_score(y, specen_oof):.3f} "
          f"calibrated AUC={roc_auc_score(y, platt_apply(platt, specen_oof)):.3f}", flush=True)

    # ------------------------------------------------------------------ #
    scr = load_screening(cols)
    print(f"[screen] {len(scr)} compounds with complete descriptors", flush=True)
    desc_scr = scr[cols].to_numpy(dtype=float)
    scaled_scr = block.transform(desc_scr)
    proba_scr = np.zeros((len(scr), len(BASE_MODELS)))
    for j, name in enumerate(BASE_MODELS):
        X = matrix_for(name, scaled_scr, np.hstack([desc_scr, block.spectral.transform(desc_scr)]))
        proba_scr[:, j] = fitted[name].predict_proba(X)[:, 1]
    specen_scr = specen.predict_proba(np.hstack([scaled_scr, proba_scr]), proba_scr)
    cal_scr = platt_apply(platt, specen_scr)

    sim = max_similarity_to_train(scr["smiles"].tolist(), train_smiles)

    out = pd.DataFrame({
        "Compound_CID": scr["Compound_CID"].values,
        "Name": scr["Name"].values,
        "smiles": scr["smiles"].values,
    })
    for j, name in enumerate(BASE_MODELS):
        out[f"{name}_proba"] = proba_scr[:, j]
        out[f"{name}_pred"] = (proba_scr[:, j] >= 0.5).astype(int)
    out["Consensus_n"] = (proba_scr >= 0.5).sum(axis=1)
    out["Voting_pred"] = (out["Consensus_n"] >= 3).astype(int)
    out["SpecEn_Moll_proba"] = specen_scr
    out["SpecEn_Moll_calibrated"] = cal_scr
    out["SpecEn_Moll_pred"] = (specen_scr >= THRESHOLD).astype(int)
    out["MaxTanimotoToTrain"] = sim
    out["InDomain"] = (sim >= ad_cut).astype(int)

    # flag training compounds that also occur in the screening library (InChIKey match)
    train_keys = set(pd.Series(labelled["InChIKey"]).dropna())
    out["InTrainingSet"] = scr["InChIKey"].isin(train_keys).astype(int).values

    out.to_excel(os.path.join(OUT_DIR, "prediction_revised.xlsx"), index=False)
    out[["Compound_CID", "Name", "smiles", "MaxTanimotoToTrain", "InDomain"]
        ].to_csv(os.path.join(OUT_DIR, "applicability_domain.csv"), index=False, encoding="utf-8-sig")

    positive = int(out["SpecEn_Moll_pred"].sum())
    summary = {
        "n_candidates": int(len(out)),
        "specen_threshold": THRESHOLD,
        "positive_rate": {
            "RF": float(out["RF_pred"].mean()), "SVM": float(out["SVM_pred"].mean()),
            "XGB": float(out["XGB_pred"].mean()), "LR": float(out["LR_pred"].mean()),
            "KNN": float(out["KNN_pred"].mean()), "Voting": float(out["Voting_pred"].mean()),
            "SpecEn_Moll": float(out["SpecEn_Moll_pred"].mean()),
        },
        "n_positive_specen": positive,
        "n_in_domain": int(out["InDomain"].sum()),
        "n_positive_in_domain": int(((out["SpecEn_Moll_pred"] == 1) & (out["InDomain"] == 1)).sum()),
        "n_unanimous_positive": int((out["Consensus_n"] == 5).sum()),
        "n_unanimous_positive_in_domain": int(((out["Consensus_n"] == 5) & (out["InDomain"] == 1)).sum()),
        "ad_cutoff_tanimoto": ad_cut,
        "n_training_compounds_in_library": int(out["InTrainingSet"].sum()),
    }
    with open(os.path.join(OUT_DIR, "prediction_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    # ------------------------------------------------------------------ #
    # the 15 experimentally tested compounds (supplied PubChem records)
    # ------------------------------------------------------------------ #
    cas_by_cid = {
        26518: "94-93-9", 7322: "97-05-2", 7432: "99-33-2", 67236: "132-54-7",
        3418: "6064-83-1", 853676: "6670-13-9", 9603659: "15325-51-6",
        135681960: "179688-53-0", 135399673: "199327-61-2", 3735253: "221142-28-5",
        91328: "25185-95-9", 5509: "26171-23-3", 2794602: "355022-17-2",
        63792: "56287-73-1", 280202: "4996-22-9",
    }
    rows = []
    pct = out["SpecEn_Moll_proba"].rank(pct=True) * 100.0
    for cid, cas in cas_by_cid.items():
        hit = out[out["Compound_CID"] == cid]
        if hit.empty:
            rows.append({"CAS": cas, "Compound_CID": cid, "Present": 0})
            continue
        r = hit.iloc[0]
        rows.append({
            "CAS": cas, "Compound_CID": cid, "Name": r["Name"], "Present": 1,
            "SpecEn_Moll_proba": r["SpecEn_Moll_proba"],
            "SpecEn_Moll_calibrated": r["SpecEn_Moll_calibrated"],
            "SpecEn_Moll_pred": r["SpecEn_Moll_pred"],
            "Consensus_n": r["Consensus_n"],
            "MaxTanimotoToTrain": r["MaxTanimotoToTrain"],
            "InDomain": r["InDomain"],
            "Percentile": float(pct.loc[hit.index[0]]),
        })
    fifteen = pd.DataFrame(rows)
    fifteen.to_csv(os.path.join(OUT_DIR, "fifteen_compounds.csv"), index=False, encoding="utf-8-sig")
    print(fifteen.to_string(index=False), flush=True)
    print(f"[15] predicted positive at {THRESHOLD:g}: {int(fifteen['SpecEn_Moll_pred'].sum())}/{len(fifteen)}; "
          f"5/5 consensus: {int((fifteen['Consensus_n'] == 5).sum())}; "
          f"in-domain: {int(fifteen['InDomain'].sum())}", flush=True)

    # ------------------------------------------------------------------ #
    # numbers consumed by specen_moll/build_report.py
    # ------------------------------------------------------------------ #
    high = out[(out["SpecEn_Moll_pred"] == 1) & (out["InDomain"] == 1) & (out["Consensus_n"] == 5)]
    stats = {
        "n_rows": int(len(out)),
        "n_pos": positive,
        "pos_rate": float(out["SpecEn_Moll_pred"].mean() * 100),
        "n_in_domain": summary["n_in_domain"],
        "in_domain_rate": float(out["InDomain"].mean() * 100),
        "n_pos_in_domain": summary["n_positive_in_domain"],
        "n_5of5": summary["n_unanimous_positive"],
        "n_5of5_in_domain": summary["n_unanimous_positive_in_domain"],
        "n_high_conf": int(len(high)),
        "high_conf_rate": float(len(high) / len(out) * 100),
        "pos_rate_base": {m: float(out[f"{m}_pred"].mean() * 100) for m in BASE_MODELS},
        "pos_rate_voting": float(out["Voting_pred"].mean() * 100),
        "n_training_in_library": summary["n_training_compounds_in_library"],
        "fifteen_positive": int(fifteen["SpecEn_Moll_pred"].sum()),
        "fifteen_5of5": int((fifteen["Consensus_n"] == 5).sum()),
        "fifteen_indomain": int(fifteen["InDomain"].sum()),
        "high_conf_top": [
            {"Compound_CID": int(r["Compound_CID"]), "Name": r["Name"],
             "SpecEn_Moll_proba": float(r["SpecEn_Moll_proba"])}
            for _, r in high.sort_values("SpecEn_Moll_proba", ascending=False).head(10).iterrows()
        ],
    }
    with open(os.path.join(OUT_DIR, "report_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
