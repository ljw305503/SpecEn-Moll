# Extract RDKit molecular descriptors and fingerprints from SMILES.
# Formula, InChI, InChIKey, 217 RDKit descriptors and fingerprint strings.
from pathlib import Path

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, MACCSkeys, rdMolDescriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.inchi import MolToInchi, MolToInchiKey

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "dataset"
SPLITS = ("train", "test")


def extract_rdkit_descriptors(input_file, output_file):
    """Read a SMILES table and write concatenated RDKit text features."""
    df1 = pd.read_excel(input_file)
    if "smiles" not in df1.columns:
        raise ValueError("the input table must contain a 'smiles' column")

    descriptor_names = [desc[0] for desc in Descriptors._descList]
    columns = ["MolFormula", "InChI", "InChIKey"] + descriptor_names + [
        "RDKFingerprint", "TopologicalFP", "MACCS",
        "AtomPairsFP", "TopologicalTorsionsFP",
        "MorganFP_2", "MorganFP_3", "molprint2D",
    ]
    results = []

    for idx, row in df1.iterrows():
        smiles = row["smiles"]
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError("invalid SMILES")
            Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL)
            mol_formula = CalcMolFormula(mol)
            inchi = MolToInchi(mol)
            inchi_key = MolToInchiKey(mol)
            descriptor_values = [Descriptors.__dict__[name](mol) for name in descriptor_names]
            rdk_fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2).ToBitString()
            topo_fp = AllChem.RDKFingerprint(mol).ToBitString()
            maccs_fp = MACCSkeys.GenMACCSKeys(mol).ToBitString()
            atom_pairs_fp = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol).ToBitString()
            topo_torsions_fp = rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(mol).ToBitString()
            morgan_fp_2 = AllChem.GetMorganFingerprintAsBitVect(mol, 2).ToBitString()
            morgan_fp_3 = AllChem.GetMorganFingerprintAsBitVect(mol, 3).ToBitString()
            molprint2D = AllChem.GetMorganFingerprint(mol, radius=2, useFeatures=True).GetNonzeroElements()
            molprint2D_str = ",".join(f"{k}:{v}" for k, v in molprint2D.items())
            results.append(
                [mol_formula, inchi, inchi_key]
                + descriptor_values
                + [rdk_fp, topo_fp, maccs_fp, atom_pairs_fp, topo_torsions_fp, morgan_fp_2, morgan_fp_3, molprint2D_str]
            )
        except Exception as e:
            print(f"SMILES {smiles} failed: {e}")
            results.append([np.nan] * len(columns))

    features_df1 = pd.DataFrame(results, columns=columns)
    df1 = pd.concat([df1, features_df1], axis=1)
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    df1.to_excel(output_file, index=False)
    print(f"Feature extraction finished, written to {output_file}")


def build_split_tables():
    """Rebuild dataset/<split>/all compounds analysis.xlsx from the canonical
    table plus dataset/split_manifest.csv (the per-split copies are not shipped)."""
    master = pd.read_excel(DATASET_DIR / "all compounds analysis.xlsx")
    manifest = pd.read_csv(DATASET_DIR / "split_manifest.csv")
    kept = manifest[manifest["dropped_missing"] == 0]
    for split in SPLITS:
        rows = kept[kept["split"] == split].sort_values("original_index")
        table = master.iloc[rows["original_index"].astype(int).to_numpy()].reset_index(drop=True)
        # the descriptor tables use the historical spelling "lable"
        table = table.rename(columns={"label": "lable"})
        out = DATASET_DIR / split / "all compounds analysis.xlsx"
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_excel(out, index=False)
        print(f"{split}: {len(table)} rows -> {out}")


if __name__ == "__main__":
    build_split_tables()
    for split in SPLITS:
        out = DATASET_DIR / split / "text_feature.xlsx"
        if out.exists():
            print(f"{out} already exists, skipping (delete it first to rebuild)")
            continue
        extract_rdkit_descriptors(DATASET_DIR / split / "all compounds analysis.xlsx", out)
