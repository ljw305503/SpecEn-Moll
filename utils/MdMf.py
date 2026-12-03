"""Append RDKit descriptors and fingerprints to the Pomacea canaliculata data table.

Inputs
------
results/SAR/Pomacea canaliculata/Pomacea canaliculata compounds analysis data-1.csv

Outputs
-------
results/SAR/Pomacea canaliculata/Pomacea canaliculata compounds analysis data-2.csv
"""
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
    # load data
    input_file1 = ROOT / "results" / "SAR" / "Pomacea canaliculata" / "Pomacea canaliculata compounds analysis data-1.csv"  # input table, must contain a SMILES column
    output_file1 = ROOT / "results" / "SAR" / "Pomacea canaliculata" / "Pomacea canaliculata compounds analysis data-2.csv"  # output path
    # read the table
    df1 = pd.read_csv(input_file1, encoding="utf-8-sig")
    # make sure the table has a 'smiles' column
    if 'smiles' not in df1.columns:
        raise ValueError("the input table must contain a 'smiles' column")
    # container for all computed features
    descriptor_names = [desc[0] for desc in Descriptors._descList]
    columns = ['MolFormula', 'InChI', 'InChIKey'] + descriptor_names + [
        'RDKFingerprint', 'TopologicalFP', 'MACCS',
        'AtomPairsFP', 'TopologicalTorsionsFP',
        'MorganFP_2', 'MorganFP_3', 'molprint2D'
    ]
    results = []
    # iterate over the SMILES and compute features
    for idx, row in df1.iterrows():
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
            # the 208 RDKit descriptors
            descriptor_values = [Descriptors.__dict__[name](mol) for name in descriptor_names]
            # fingerprint features
            rdk_fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2).ToBitString()# RDKFingerprint
            topo_fp = AllChem.RDKFingerprint(mol).ToBitString()# TopologicalFP
            maccs_fp = MACCSkeys.GenMACCSKeys(mol).ToBitString()# MACCS
            atom_pairs_fp = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol).ToBitString()# AtomPairsFP
            topo_torsions_fp = rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(mol).ToBitString()# TopologicalTorsionsFP
            morgan_fp_2 = AllChem.GetMorganFingerprintAsBitVect(mol, 2).ToBitString()# MorganFP_2
            morgan_fp_3 = AllChem.GetMorganFingerprintAsBitVect(mol, 3).ToBitString()# MorganFP_3
            # molprint2D
            molprint2D = AllChem.GetMorganFingerprint(mol, radius=2, useFeatures=True).GetNonzeroElements()
            molprint2D_str = ",".join(f"{k}:{v}" for k, v in molprint2D.items())# serialise as a string
            # append the row
            results.append(
                [mol_formula, inchi, inchi_key] +
                descriptor_values +
                [rdk_fp, topo_fp, maccs_fp, atom_pairs_fp, topo_torsions_fp, morgan_fp_2, morgan_fp_3, molprint2D_str])
        except Exception as e:
            print(f"SMILES {smiles} failed: {e}")
            results.append([np.nan] * len(columns))
        # build the feature DataFrame
        features_df1 = pd.DataFrame(results, columns=columns)
    # merge original data and features
    df1 = pd.concat([df1, features_df1], axis=1)
    # write to CSV
    df1.to_csv(output_file1, index=False)
    print(f"Feature extraction finished, written to {output_file1}")


if __name__ == "__main__":
    main()
