# # Extraction of labelled molecular graphs
from pathlib import Path

import pandas as pd
import numpy as np
from rdkit import Chem
import torch
from torch_geometric.data import Data
import networkx as nx
from rdkit.Chem import Draw
import os
import concurrent.futures
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Load data
# input_file = "../dataset/train/all compounds analysis.xlsx"# Input compound table, must contain a SMILES column
# output_file_gnn = "../dataset/train/pc-gnn.pt"# Output in GNN format
# output_image_folder = "../results/fsl/structures"# Output GNN image folder
def get_pc_gnn(input_file,output_file_gnn,output_image_folder):
    # Read the table
    df = pd.read_excel(input_file)
    # Ensure the data contains a 'smiles' column
    if 'smiles' not in df.columns:
        raise ValueError("The input table must contain a 'smiles' column!")
    # List used to store the GNN graph data
    graph_data = []
    labels = []  # Renamed the variable to avoid shadowing
    # Output GNN image folder
    os.makedirs(output_image_folder, exist_ok=True)
    # Atom type mapping dictionary
    ATOM_TYPE_MAPPING = {'C': 1, 'N': 2, 'O': 3, 'F': 4, 'P': 5, 'S': 6, 'Cl': 7, 'Br': 8, 'I': 9}
    for idx, row in df.iterrows():
        smiles = row['smiles']
        current_label = int(row['lable'])  # Use a temporary variable to store the current label
        try:
            # Molecule object processing
            mol = Chem.MolFromSmiles(smiles)
            if not mol:
                raise ValueError("Invalid SMILES")
            Chem.SanitizeMol(mol)

            # Build the molecular graph
            G = nx.Graph()

            # Add node features
            for atom in mol.GetAtoms():
                features = [
                    ATOM_TYPE_MAPPING.get(atom.GetSymbol(), 0),  # Atom type
                    atom.GetDegree(),  # Degree
                    atom.GetImplicitValence()  # Implicit valence
                ]
                G.add_node(atom.GetIdx(), features=features)

            # Add edge features
            for bond in mol.GetBonds():
                i = bond.GetBeginAtomIdx()
                j = bond.GetEndAtomIdx()
                bond_type = bond.GetBondTypeAsDouble()
                G.add_edge(i, j, bond_type=bond_type)

            # Convert to PyG format
            edge_index = []
            edge_attr = []
            for u, v, data in G.edges(data=True):
                # Bidirectional edges
                edge_index.extend([[u, v], [v, u]])
                # Edge features: bond type + aromaticity
                edge_features = [data['bond_type'], bond.GetIsAromatic()]
                edge_attr.extend([edge_features, edge_features])

            # Build the data object
            data = Data(
                x=torch.tensor([n[1]['features'] for n in G.nodes(data=True)], dtype=torch.float),
                edge_index=torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
                edge_attr=torch.tensor(edge_attr, dtype=torch.float),
                y=torch.tensor([current_label], dtype=torch.long)  # Use the current label
            )

            # Save the data and label
            graph_data.append(data)
            labels.append(current_label)  # Append to the label list
            # Generate the labelled molecular image
            img = Draw.MolToImage(mol)
            img.save(os.path.join(output_image_folder, f"mol_{idx}_L1-{current_label}.png"))
        except Exception as e:
            print(f"Processing failed: {smiles}, error: {str(e)}")
            continue
    # Save the dataset
    torch.save(graph_data, output_file_gnn)
    # Build the statistics report
    stats = pd.DataFrame({
        'Generated labels': labels,
    })
    print(f"\nTotal samples: {len(df)}, valid samples: {len(graph_data)}")
    print(f"GNN data saved to: {output_file_gnn}")

# get_pc_gnn(input_file,output_file_gnn,output_image_folder)

def get_pc_gnn_1(input_file,output_file_gnn):
    # Read the table
    df = pd.read_excel(input_file)
    # Ensure the data contains a 'smiles' column
    if 'smiles' not in df.columns:
        raise ValueError("The input table must contain a 'smiles' column!")
    # List used to store the GNN graph data
    graph_data = []
    # Atom type mapping dictionary
    ATOM_TYPE_MAPPING = {'C': 1, 'N': 2, 'O': 3, 'F': 4, 'P': 5, 'S': 6, 'Cl': 7, 'Br': 8, 'I': 9}
    for idx, row in df.iterrows():
        smiles = row['smiles']
        try:
            # Molecule object processing
            mol = Chem.MolFromSmiles(smiles)
            if not mol:
                raise ValueError("Invalid SMILES")
            Chem.SanitizeMol(mol)

            # Build the molecular graph
            G = nx.Graph()

            # Add node features
            for atom in mol.GetAtoms():
                features = [
                    ATOM_TYPE_MAPPING.get(atom.GetSymbol(), 0),  # Atom type
                    atom.GetDegree(),  # Degree
                    atom.GetImplicitValence()  # Implicit valence
                ]
                G.add_node(atom.GetIdx(), features=features)

            # Add edge features
            for bond in mol.GetBonds():
                i = bond.GetBeginAtomIdx()
                j = bond.GetEndAtomIdx()
                bond_type = bond.GetBondTypeAsDouble()
                G.add_edge(i, j, bond_type=bond_type)

            # Convert to PyG format
            edge_index = []
            edge_attr = []
            for u, v, data in G.edges(data=True):
                # Bidirectional edges
                edge_index.extend([[u, v], [v, u]])
                # Edge features: bond type + aromaticity
                edge_features = [data['bond_type'], bond.GetIsAromatic()]
                edge_attr.extend([edge_features, edge_features])

            # Build the data object
            data = Data(
                x=torch.tensor([n[1]['features'] for n in G.nodes(data=True)], dtype=torch.float),
                edge_index=torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
                edge_attr=torch.tensor(edge_attr, dtype=torch.float)
            )
            graph_data.append(data)
        except Exception as e:
            print(f"Processing failed: {smiles}, error: {str(e)}")
            continue
    print(graph_data[0])
    torch.save(graph_data, output_file_gnn)
    return graph_data


def main():
    """Build labelled molecular graphs (PyG .pt) for the train and test splits.

    Reads ``dataset/{train,test}/all compounds analysis.xlsx`` and writes
    ``dataset/{train,test}/pc-gnn.pt`` plus per-molecule structure PNGs under
    ``results/gnn_structures/``.
    """
    root = Path(__file__).resolve().parents[1]
    for split in ("train", "test"):
        get_pc_gnn(
            root / "dataset" / split / "all compounds analysis.xlsx",
            root / "dataset" / split / "pc-gnn.pt",
            str(root / "results" / "gnn_structures" / split),
        )


if __name__ == "__main__":
    main()
