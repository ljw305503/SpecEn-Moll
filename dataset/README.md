# Dataset

This directory contains every input data artefact used by the SpecEn-Moll pipeline.
All data in this directory are released under **CC BY-NC-ND 4.0** (see the root `LICENSE`);
when reusing them, please cite the SpecEn-Moll article (see `CITATION.cff` in the
repository root).

## File inventory

| Path | Rows | Description |
|---|---|---|
| `all compounds analysis.xlsx` | 262 | Canonical labelled compound table. |
| `split_manifest.csv` | 262 | `Number` -> `train` / `test` assignment for the hold-out split. |
| `train/` | 182 | Training fold (`all compounds analysis.xlsx`, `text_feature.xlsx`, `pc-gnn.pt`). |
| `test/` | 78 | Hold-out test fold (46 inactive / 32 active; same three files). |
| `prediction/Additional file 7.csv` | 8,879 | PubChem screening-candidate export (post-filter source records). |
| `prediction/prediction_text_feature.xlsx` | 8,875 | Computed RDKit descriptor table for screening candidates (regenerable with `python utils/pre-com.py`). The scored screening library used in the article is **8,872** compounds (`results/screening/`). |
| `cas_cid_mapping.csv` | 15 | PubChem CID -> CAS crosswalk for the 15 experimentally tested compounds. |
| `bz1_bz9_activity_toxicity.csv` | 10 | Bz-Bz9 SMILES, mean mortality rate and mean toxicity rate (consumed by `utils/bz_series_activity_toxicity.py`). |
| `Oncomelania hupensis compounds analysis data.xlsx` | — | Species-level experimental data (SAR analysis). |
| `Pomacea canaliculata compounds analysis data.xlsx` | — | Species-level experimental data (SAR analysis). |
| `Deroceras reticulatum compounds analysis data.xlsx` | — | Species-level experimental data (SAR analysis). |
| `Cornu aspersum data.xlsx` | — | Species-level experimental data (SAR analysis). |

## Columns

### `all compounds analysis.xlsx` (canonical table)

| Column | Meaning |
|---|---|
| `Number` | Compound identifier (1-based, unique). |
| `smiles` | Isomeric SMILES of the compound. |
| `label` | Molluscicidal activity label: `1` = active, `0` = inactive. |

After the two rows with missing RDKit descriptors are dropped, **260 compounds** remain
(114 active / 146 inactive, active fraction 0.438). The modelling split is
`train_test_split(..., test_size=0.3, random_state=42)` -> 182 train / 78 test, and is
recorded verbatim in `split_manifest.csv`.

### `train/text_feature.xlsx` and `test/text_feature.xlsx`

Built from `all compounds analysis.xlsx` with `utils/extract_rdkit_descriptors.py`:
- identifier columns: `MolFormula`, `InChI`, `InChIKey`, `smiles`;
- the full set of RDKit numeric descriptors (217 columns);
- fingerprint bit-strings (`RDKFingerprint`, `TopologicalFP`, `MACCS`, `AtomPairsFP`,
  `TopologicalTorsionsFP`, `MorganFP_2`, `MorganFP_3`, `molprint2D`);
- the activity column keeps the **historical spelling `lable`** (instead of `label`) for
  backwards compatibility with the existing artefacts; its values are the same 0/1 labels.

`pc-gnn.pt` in each split folder is a row-aligned PyTorch Geometric graph list
(`utils/pc_gnn.py`).

### `prediction/Additional file 7.csv`

PubChem screening-candidate export used to build the descriptor table. Key columns
used downstream: `Compound_CID`, `Name`, `SMILES`, `InChIKey`. The remaining columns
are the PubChem record fields (synonyms, formula, physicochemical properties,
literature/patent links, and `Create_Date` = the PubChem compound-record creation
date in `YYYYMMDD` format). Only `smiles`, `Compound_CID` and `Name` are carried into
the model input; the other PubChem numeric columns are deliberately excluded (see
`utils/pre-com.py`). The screening library size reported in the article and in
`results/screening/` is **8,872** compounds.

Row accounting for the scored library: `Additional file 7.csv` contains 8,879
post-filter records. The released `prediction_text_feature.xlsx` contains 8,875
rows; four hypervalent-bromine records (CIDs 144898186, 148301734, 163705637 and
164019570) fail RDKit sanitization and are absent from this table. `specen_moll/predict.py`
then drops the three rows with missing numeric descriptors (CIDs 153031666, 142460206
and 176044032), leaving the 8,872 scored compounds reported in the article. Thus
`Additional file 7.csv` is the post-filter candidate set, not the pre-filter input.
`utils/pre-com.py` writes failed SMILES as all-NaN rows rather than dropping them;
regenerating from the current CSV would therefore produce 8,879 descriptor rows, and
the same seven records would be removed downstream to recover 8,872.

CID 280202 (CAS 4996-22-9, 2,2-dihydroxy-1-(4-nitrophenyl)ethanone) is stored as a
regular record. Its SMILES is the open-chain glyoxal form
(`O=CC(=O)c1ccc([N+](=O)[O-])cc1`, InChIKey ILVKBBGIGNSVDO-UHFFFAOYSA-N) that the
model used; the PubChem record for this CID lists the geminal-diol form
(C8H7NO5, InChIKey DUGSDYIJZMWGNA-UHFFFAOYSA-N), so the row's molecular formula and
physicochemical columns follow the stored glyoxal SMILES.

### `cas_cid_mapping.csv`

| Column | Meaning |
|---|---|
| `Compound_CID` | PubChem CID of one of the 15 experimentally tested compounds. |
| `CAS` | CAS registry number for that compound. |

### `bz1_bz9_activity_toxicity.csv`

| Column | Meaning |
|---|---|
| `Compound` | Short name (`Bz` ... `Bz9`). |
| `SMILES` | Isomeric SMILES. |
| `Mean mortality rate` | Mean mortality rate (%) against the target mollusc. |
| `Mean toxicity rate` | Mean toxicity rate (%) in the cytotoxicity/toxicity assay. |

## Provenance and dates

- **Labelled activity data (`all compounds analysis.xlsx`)**: compiled from the
  literature (PubMed, SciFinder and Web of Science; literature data cut-off
  **14 April 2025**) and supplemented with the authors' own experiments performed
  between **May and September 2025**. Binary labels follow the potency criteria in
  the article (mortality >= 50% at 72 h and <= 5 mg/L, or at 24 h and <= 20 mg/L,
  or a recognised positive control).
- **Screening library (`prediction/Additional file 7.csv`)**: retrieved from PubChem
  (<https://pubchem.ncbi.nlm.nih.gov>), **release 2025-07**, then filtered by the
  hierarchical virtual-screening criteria described in the article. Note that each
  record's own `Create_Date` is the PubChem compound-record creation date, not the
  download date.
- **CID -> CAS crosswalk (`cas_cid_mapping.csv`)**: CAS numbers for the 15
  experimentally tested compounds, retrieved from PubChem together with the
  screening library (**release 2025-07**).
- **Bz1-Bz9 data (`bz1_bz9_activity_toxicity.csv`)**: the authors' own experimental
  activity and toxicity measurements for the optimised benzaldehyde oxime ether
  series (assays performed **May-September 2025**).
- **ECOTOX substructure analysis**: acute fish toxicity records retrieved from the
  ECOTOX Knowledgebase (<https://cfpub.epa.gov/ecotox/>), data cut-off
  **14 May 2025**.

If a reviewer requires exact download timestamps rather than database release
identifiers, the PubChem and ECOTOX retrieval dates above should be replaced with
the precise download dates recorded in the authors' data-management log.
