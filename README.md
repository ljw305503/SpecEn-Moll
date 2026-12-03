# SpecEn-Moll

Code and data for:

**SpecEn-Moll: a spectral-clustering-enhanced ensemble framework for data-constrained molluscicide discovery with ecotoxicology-informed molecular optimization**

SpecEn-Moll is a binary classifier (active / inactive) for molluscicidal compounds. It concatenates
RDKit numeric descriptors with a two-dimensional spectral embedding of a descriptor-similarity graph
and combines five base learners - random forest (RF), support vector machine (SVM), XGBoost (XGB),
logistic regression (LR) and *k*-nearest neighbours (KNN) - through an adaptive ensemble fusion
module (AEFM). Majority voting over the five learners is included as a non-learned baseline.

This repository is the reference implementation for the study in this article: every performance
number is produced by the scripts in `specen_moll/`, and every reported table can be regenerated
from the data and seeds distributed here.

## Repository layout

```
dataset/                     modelling data, hold-out split, screening library, species SAR tables
specen_moll/                 modelling and evaluation pipeline (this paper's code)
  features.py                descriptor matrix + out-of-sample (Nystrom) spectral embedding
  specen.py                  AEFM: PyTorch gating network over the five base probabilities
  delong.py                  paired DeLong test for ROC AUC
  cv_eval.py                 10 x 5 repeated stratified nested CV, nested thresholds, bagging
  scaffold_cv.py             Bemis-Murcko scaffold-grouped CV (extrapolation estimate)
  feature_ablation.py        textual / spectral / combined input ablation (SI Table S3)
  predict.py                 final fit, full screening, applicability domain, 15-compound audit
utils/                       chemistry utilities used to build the data and the SI analyses
  extract_rdkit_descriptors.py   RDKit descriptors and fingerprints -> text_feature.xlsx
  pre-com.py                     descriptor table for the screening library
  spectral_embedding.py          legacy similarity-graph embedding (not used by SpecEn-Moll)
  pc_gnn.py                      molecular graphs -> pc-gnn.pt
  MdMf.py                        molecular formula helpers
  sar_oncomelania_hupensis.py        species-level SAR (Oncomelania hupensis)
  sar_pomacea_canaliculata.py        species-level SAR (Pomacea canaliculata)
  sar_deroceras_reticulatum.py       species-level SAR (Deroceras reticulatum)
  sar_all_compounds.py               Spearman screening + clustering over all compounds
  ecotox_substituent_clustering.py   ecotoxicology substituent clustering
  bz_series_activity_toxicity.py     Bz1-Bz9 activity/toxicity balance
  spearmanr_nor.py               rank-correlation helper
results/
  cv/                        cross-validation tables, DeLong output, OOF scores
  screening/                 screening predictions, applicability domain, 15-compound audit
  SAR/  safe/  compound Bz1-Bz9/   SI analyses (figures and tables)
requirements.txt
```

## Dataset

`dataset/all compounds analysis.xlsx` is the canonical table (262 compounds; columns `Number`,
`smiles`, `label`). The derived descriptor tables `dataset/train/text_feature.xlsx` and
`dataset/test/text_feature.xlsx` keep the historical spelling `lable` of the activity column.

After dropping rows with missing descriptors, **260 compounds** remain: **114 active / 146 inactive**
(active fraction 0.438). The modelling split is
`train_test_split(..., test_size=0.3, random_state=42)`:

| Split | Path | Rows | Composition |
|---|---|---|---|
| Train | `dataset/train/` | 182 | see `dataset/split_manifest.csv` |
| Test (hold-out) | `dataset/test/` | 78 | 46 inactive / 32 active |

Both splits contain `text_feature.xlsx` (RDKit descriptors, formula, InChI and fingerprint strings)
and `pc-gnn.pt` (PyTorch Geometric graphs, row-aligned).

Screening library:

| File | Content |
|---|---|
| `dataset/prediction/Additional file 7.csv` | PubChem screening-candidate export (CID, name, SMILES) |
| `dataset/prediction/prediction_text_feature.xlsx` | descriptor table for the screening library |

Species-level experimental data used by the SAR/ecotoxicology analyses are
`Oncomelania hupensis`, `Pomacea canaliculata`, `Deroceras reticulatum` and `Cornu aspersum` tables
in `dataset/`.

## Features (219 dimensions)

1. **217 numeric RDKit descriptors** from `text_feature.xlsx`. The thirteen identifier-like columns
   (formula, InChI, InChIKey, SMILES, fingerprint strings) are excluded: they were previously
   label-encoded into pseudo-features and are not valid predictors.
2. **2 spectral coordinates** (`specen_moll/features.py::SpectralProjector`). After
   standardisation and PCA (95% variance), rows are L2-normalised and the cosine affinity is
   clipped to `[0, 1]`. The symmetrically normalised affinity
   `S = D^-1/2 W D^-1/2` is eigendecomposed and the two leading (largest) eigenpairs are kept;
   the reference embedding is `E_ref = U sqrt(Lambda)`. The decomposition is fitted **once on
   the reference set** (outer training fold in CV; all 260 compounds for screening). New
   compounds are projected with the degree-normalised Nystrom formula
   `E_new = B U Lambda^-1/2` instead of refitting the graph.

RF and XGB consume the unscaled 219-dimensional matrix; SVM, LR and KNN consume the
standardised matrix (scaler fitted on the training part only).

## Model

| Model | Definition |
|---|---|
| RF / SVM / XGB / LR / KNN | scikit-learn / XGBoost classifiers; hyper-parameters chosen by inner 3-fold `GridSearchCV` scored on ROC AUC |
| Voting | consensus fraction `(p_i >= 0.5).mean()` over the five base learners; the CV/bagged threshold is chosen by the same nested or bagged rule as the other models. In screening, `Voting_pred` is the hard rule `Consensus_n >= 3` |
| **SpecEn-Moll** | AEFM: `w = softmax(MLP([x, p]))`, `score = sum_i w_i p_i`, trained with binary cross-entropy on inner out-of-fold base probabilities |

Implementation details (`specen_moll/specen.py`):

- input `[x, p]` = 219 standardised features + 5 base probabilities; three linear layers with
  ReLU activations (224 -> 224 -> 112 -> 5), no dropout, Adam, mini-batches of 32;
- **5 independently initialised gates are trained per fold and their outputs averaged** - the seed
  ensemble is part of the model definition, not a post-hoc trick;
- screening / deployment threshold **0.75** for SpecEn-Moll (0.5 for the base models). This is the
  bagged operating point that maximises accuracy and MCC on the repeat-averaged SpecEn-Moll
  scores in `results/cv/oof_scores_bagged.csv` (see also `threshold_analysis.csv` and
  `table1_bagged.csv`).

## Evaluation protocol

- **10 x 5 repeated stratified nested CV** (`RepeatedStratifiedKFold`, 5 folds, 10 repeats,
  `random_state=42`). Inside every outer fold the whole chain - scaling, PCA, spectral embedding,
  grid search and gate training - is fitted on the outer training part only.
- **Nested thresholds.** Each outer fold chooses its operating point on *inner* out-of-fold scores
  by maximising balanced accuracy over the unique rounded score values (Youden / balanced-accuracy
  sweep in `balanced_threshold()`). The same rule is applied to all seven models, so no model
  benefits from a hand-tuned threshold. Per-repeat metrics use the mean of that repeat's five
  fold-specific thresholds.
- **Bagging.** Out-of-fold scores from the 10 repeats are averaged per compound. On these bagged
  scores each model gets one post-hoc operating point (accuracy maximum; MCC breaks ties; grid
  0.20-0.85, step 0.005). The bagged scores feed `table1_bagged.csv`, `threshold_analysis.csv`,
  `max_accuracy.csv` and the pooled DeLong test. The screening weights themselves are refit on all
  260 compounds in `predict.py`, which then applies the SpecEn-Moll threshold 0.75 chosen above.
- **DeLong test** at two levels: per repeat (about 52 test compounds, low power) and pooled over the
  bagged scores (n = 260, highest power).
- **Scaffold-grouped CV.** Bemis-Murcko scaffolds (101 distinct scaffolds for the 260 compounds;
  acyclic molecules share the empty scaffold) are
  distributed over 5 folds by a size-balanced greedy assignment, repeated 5 times (25 folds). No
  scaffold appears in both training and test part; this is the extrapolation estimate.

## Results

Random split, per-repeat mean +- SD over the 10 repeats (`results/cv/table1_repeated_cv.csv`):

| Model | AUC | Accuracy | F1 | MCC |
|---|---|---|---|---|
| RF | 0.904 +- 0.011 | 0.825 +- 0.019 | 0.782 +- 0.014 | 0.645 +- 0.039 |
| SVM | 0.903 +- 0.012 | 0.828 +- 0.010 | 0.795 +- 0.015 | 0.649 +- 0.020 |
| XGB | 0.891 +- 0.010 | 0.804 +- 0.021 | 0.767 +- 0.020 | 0.601 +- 0.041 |
| LR | 0.867 +- 0.020 | 0.828 +- 0.012 | 0.798 +- 0.019 | 0.651 +- 0.026 |
| KNN | 0.907 +- 0.011 | 0.840 +- 0.010 | 0.810 +- 0.014 | 0.675 +- 0.020 |
| Voting | 0.875 +- 0.014 | 0.836 +- 0.009 | 0.801 +- 0.011 | 0.666 +- 0.017 |
| **SpecEn-Moll** | **0.915 +- 0.015** | **0.861 +- 0.018** | **0.834 +- 0.019** | **0.717 +- 0.036** |

Bagged out-of-fold scores (`results/cv/table1_bagged.csv`, from `oof_scores_bagged.csv`):
SpecEn-Moll reaches the highest AUC (0.931), followed by KNN (0.923), SVM (0.911), RF (0.908),
Voting (0.903), XGB (0.901) and LR (0.886). SpecEn-Moll also leads on accuracy (0.896) and MCC
(0.794); KNN is next (0.865 / 0.729). The paired DeLong test on the 260 bagged scores is
significant only versus LR (pooled: p = 0.032 vs LR, 0.122 vs XGB, 0.154 vs RF, 0.291 vs SVM,
0.615 vs KNN); see `results/cv/delong_summary.csv` and the bagged rows of
`results/cv/delong_per_repeat.csv`. Repeat-level paired t-tests with Holm correction are in
`results/cv/table_s6_paired_ttest.csv`.

With the threshold tuned per model on the bagged scores, the highest attainable accuracy is
0.896 for SpecEn-Moll (at 0.75), 0.865 for KNN (at 0.56) and 0.842 for Voting (at 0.80)
(`results/cv/max_accuracy.csv`; SpecEn-Moll sweep in `threshold_analysis.csv`).

Scaffold-grouped CV (`results/cv/scaffold_split.csv`, per-repeat mean +- SD):

| Model | AUC | AUC (bagged) |
|---|---|---|
| KNN | 0.829 +- 0.020 | 0.842 |
| SVM | 0.823 +- 0.035 | 0.835 |
| SpecEn-Moll | 0.807 +- 0.029 | 0.810 |
| Voting | 0.796 +- 0.025 | 0.815 |
| RF | 0.784 +- 0.021 | 0.792 |
| XGB | 0.764 +- 0.017 | 0.768 |
| LR | 0.723 +- 0.022 | 0.740 |

Feature-block ablation (SI Table S3, `results/cv/table_s3_feature_blocks.csv`): under the same
protocol the combined 219-dimensional input raises accuracy for all five base learners and
Voting relative to the 217 textual descriptors; AUC-ROC also increases except for a 0.002
decrease for LR. The 2-D spectral block alone reaches only 0.784-0.836 AUC. SpecEn-Moll is
reported on the combined block only, as in the article.

The drop from the random-split values is the expected extrapolation penalty. It is reported as-is:
the AEFM advantage is an interpolation result and does not transfer to unseen scaffolds, where the
simplest learners (KNN, SVM) are strongest.

## Virtual screening

`results/screening/prediction_revised.xlsx` scores **8,872** screening-library compounds
(`results/screening/prediction_summary.json`).

| Step | Count |
|---|---|
| Candidates | 8,872 |
| SpecEn-Moll positive at 0.75 | 1,706 (19.2%) |
| Inside applicability domain | 7,339 (82.7%) |
| Positive and in-domain | 1,608 |
| 5/5 consensus positive | 1,411 |
| High-confidence (positive + in-domain + 5/5) | 574 |

The applicability domain is the maximum ECFP4 Tanimoto similarity to the 260 training compounds,
cut at the 5th percentile of the training-set leave-one-out nearest-neighbour distribution
(0.186). Every candidate carries `InDomain`, `MaxTanimotoToTrain`, per-model probabilities,
`Consensus_n` and an `InTrainingSet` flag. Five screened compounds duplicate training compounds and
are flagged. `results/screening/fifteen_compounds.csv` audits all 15 experimentally tested
compounds used in this study (all 15 SpecEn-Moll-positive at 0.75, all 5/5 consensus, all
in-domain, all in the 574 high-confidence set).

## Reproducing the results

```bash
pip install -r requirements.txt

python -m specen_moll.cv_eval        # 10x5 nested CV + nested thresholds + bagging + DeLong
python -m specen_moll.scaffold_cv    # 5x5 Murcko scaffold-grouped CV
python -m specen_moll.predict        # final fit and full screening
```

Outputs are written to `results/cv/` and `results/screening/`. All random seeds are
fixed (`random_state=42` for the outer splits, fold-dependent seeds for the inner splits and the
gates). The CV scripts set `torch.set_num_threads(1)` and rely on joblib for fold-level
parallelism; no GPU is required.

The SI analyses are produced by the scripts in `utils/`, which must be run from the repository
root. For example, `python utils/sar_all_compounds.py` reads
`results/SAR/combing/all compounds analysis3.csv` and writes the Spearman correlation ranking,
rain-cloud plots and the fingerprint clustering (UMAP, dendrogram, cluster structures) back to
`results/SAR/combing/`.

## Environment

Tested with Python 3.12 on CPU (Windows). `requirements.txt` lists the direct dependencies:
numpy, pandas, scipy, scikit-learn, xgboost, torch, rdkit, networkx, torch-geometric, joblib,
openpyxl, umap-learn, tqdm, matplotlib and seaborn.

## Citation

Please cite the SpecEn-Moll article together with this repository. Citation metadata
(authors, affiliations, version, release date) is maintained in
[`CITATION.cff`](CITATION.cff); the article DOI will be added there once assigned.

Data in `dataset/` and result artefacts in `results/` are released under
CC BY-NC-ND 4.0; the code is released under MIT (see `LICENSE`).
