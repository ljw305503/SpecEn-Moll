# Extract molecular descriptors and fingerprint features with RDKit: molecular formula,
# InChI, InChIKey and the 217 RDKit descriptors plus molecular fingerprints, all derived
# from the SMILES column of an input table.
from pathlib import Path

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, MACCSkeys, rdMolDescriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.inchi import MolToInchi, MolToInchiKey
from rdkit import DataStructs

ROOT = Path(__file__).resolve().parents[1]


def main():
    # load data (screening library: PubChem candidate compounds)
    input_file = ROOT / "dataset" / "prediction" / "Additional file 7.csv"  # input table, must contain a SMILES column
    output_file = ROOT / "dataset" / "prediction" / "prediction_text_feature.xlsx"  # output path

    # read the table
    df = pd.read_csv(input_file, encoding="utf-8-sig")
    if "SMILES" in df.columns and "smiles" not in df.columns:
        df = df.rename(columns={"SMILES": "smiles"})
    # make sure the table has a 'smiles' column
    if 'smiles' not in df.columns:
        raise ValueError("the input table must contain a 'smiles' column")
    # keep identifier columns only; the remaining PubChem numeric columns stay out of the
    # feature table so they cannot leak into the model input
    df = df[[c for c in ("smiles", "Compound_CID", "Name") if c in df.columns]]

    # container for all computed features
    descriptor_names = [desc[0] for desc in Descriptors._descList]
    columns = ['Mol', 'MolFormula', 'InChI', 'InChIKey'] + descriptor_names + [
        'RDKFingerprint', 'TopologicalFP', 'MACCS',
        'AtomPairsFP', 'TopologicalTorsionsFP',
        'MorganFP_2', 'MorganFP_3',
        'molprint2D'
    ]
    results = []
    print(columns)
    # iterate over the SMILES and compute features
    for idx, row in df.iterrows():
        smiles = row['smiles']
        try:
            # convert SMILES to a molecule object
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError("invalid SMILES")
            Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL)
            norm_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
            # molecular formula, InChI and InChIKey
            mol_formula = CalcMolFormula(mol)
            inchi = MolToInchi(mol)
            inchi_key = MolToInchiKey(mol)

            # the 217 RDKit descriptors
            descriptor_values = [Descriptors.__dict__[name](mol) for name in descriptor_names]

            # fingerprint features
            rdk_fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2).ToBitString()  # RDKFingerprint
            topo_fp = AllChem.RDKFingerprint(mol).ToBitString()  # TopologicalFP
            maccs_fp = MACCSkeys.GenMACCSKeys(mol).ToBitString()  # MACCS
            atom_pairs_fp = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol).ToBitString()  # AtomPairsFP
            topo_torsions_fp = rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(mol).ToBitString()  # TopologicalTorsionsFP
            morgan_fp_2 = AllChem.GetMorganFingerprintAsBitVect(mol, 2).ToBitString()  # MorganFP_2
            morgan_fp_3 = AllChem.GetMorganFingerprintAsBitVect(mol, 3).ToBitString()  # MorganFP_3

            # molprint2D
            molprint2D = AllChem.GetMorganFingerprint(mol, radius=2, useFeatures=True).GetNonzeroElements()
            molprint2D_str = ",".join(f"{k}:{v}" for k, v in molprint2D.items())  # serialise as a string
            # append the row
            results.append(
                [mol, mol_formula, inchi, inchi_key] +
                descriptor_values +
                [
                    rdk_fp, topo_fp, maccs_fp,
                 atom_pairs_fp, topo_torsions_fp, morgan_fp_2, morgan_fp_3,
                molprint2D_str]
            )

        except Exception as e:
            print(f"SMILES {smiles} failed: {e}")
            results.append([np.nan] * len(columns))

        # build the feature DataFrame
        features_df = pd.DataFrame(results, columns=columns)

    # merge original data and features
    df = pd.concat([df, features_df], axis=1)

    # write to the Excel file
    df.to_excel(output_file, index=False)
    print(f"Feature extraction finished, written to {output_file}")

    success_count = sum(1 for x in results if not pd.isna(x[0]))  # a non-null first feature marks success
    fail_count = len(df) - success_count
    print(f"\n=== Processing summary ===")
    print(f"Compounds parsed successfully: {success_count}")
    print(f"Compounds that failed to parse: {fail_count}")


if __name__ == "__main__":
    main()
