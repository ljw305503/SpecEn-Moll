import torch
import os
from pathlib import Path
import numpy as np
from sklearn.manifold import SpectralEmbedding
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem import AllChem
from rdkit import DataStructs
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import _pickle


def enhanced_feature_extractor(graph_data, smiles_list):
    """Enhanced feature extraction: graph statistics, topological descriptors and fingerprints."""
    feature_list = []
    for data, smiles in zip(graph_data, smiles_list):
        mol = Chem.MolFromSmiles(smiles)
        # graph-level features
        node_feat = data.x.mean(dim=0).numpy()
        edge_feat = data.edge_attr.mean(dim=0).numpy()
        # topological descriptors
        topo_feat = [
            Descriptors.NumAromaticRings(mol),  # number of aromatic rings
            Descriptors.TPSA(mol),  # polar surface area
            Descriptors.MolLogP(mol),  # lipophilicity
            Descriptors.NumRotatableBonds(mol),  # rotatable bonds
            Descriptors.MolWt(mol),  # molecular weight
            Descriptors.NumHDonors(mol),  # hydrogen-bond donors
            Descriptors.NumHAcceptors(mol),  # hydrogen-bond acceptors
            rdMolDescriptors.CalcNumAtoms(mol),  # total atom count
            rdMolDescriptors.CalcNumHeteroatoms(mol)  # heteroatom count
        ]
        # RDKit fingerprint (Morgan fingerprint)
        fp = AllChem.GetHashedMorganFingerprint(mol, 2, nBits=2048)
        fp_array = np.zeros((2048,))
        DataStructs.ConvertToNumpyArray(fp, fp_array)
        # concatenate all feature blocks
        combined_feat = np.concatenate([node_feat, edge_feat, topo_feat, fp_array])
        feature_list.append(combined_feat)
    return np.array(feature_list)

def dynamic_constraint_matrix(X):
        """Build the dynamic affinity matrix used by the spectral embedding."""
        k = int(np.sqrt(len(X)))  # adaptive neighbour count
        # similarity matrix
        X_normalized = X / np.linalg.norm(X, axis=1, keepdims=True)
        sim_matrix = X_normalized @ X_normalized.T
        min=np.min(sim_matrix)
        max=np.max(sim_matrix)
        sim_matrix=(sim_matrix-min)/(max-min)
        # adaptive sparsification (kept for reference)
        # nbrs = NearestNeighbors(n_neighbors=k).fit(X)
        # *nbrs.kneighbors_graph(X).toarray()
        return sim_matrix


def data_enhanced(graph_path,file_path):
    # file_path = "../dataset/train/pc-gnn.pt"
    try:
        # try loading with weights_only=True first
        graph_data = torch.load(graph_path, weights_only=True)
    except _pickle.UnpicklingError:
        print("Loading with weights_only=True failed, retrying with weights_only=False...")
        # fall back to weights_only=False
        graph_data = torch.load(graph_path, weights_only=False)
    df = pd.read_excel(file_path)
    # enhanced feature extraction
    X = enhanced_feature_extractor(graph_data, df['smiles'])
    # feature standardisation
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    # PCA to reduce dimensionality and remove noise
    pca = PCA(n_components=0.95)  # keep 95% of the variance
    X_pca = pca.fit_transform(X_scaled)
    # y = np.array([data.y.item() for data in graph_data])
    return X_pca

def get_embedding(graph_path,file_path,k=2):
    X_pca= data_enhanced(graph_path,file_path)
    # build the dynamic affinity matrix
    sim_matrix = dynamic_constraint_matrix(X_pca)
    # for i in range(sim_matrix.shape[0]):
    #     print(sim_matrix[i])
    # print(np.sum(sim_matrix))
    embedding = SpectralEmbedding(n_components=k, affinity='precomputed')
    X_emb = embedding.fit_transform(sim_matrix)
    # print(X_emb)
    return X_emb

if __name__ == "__main__":
    DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
    x_emb = get_embedding(
        DATASET_DIR / "train" / "pc-gnn.pt",
        DATASET_DIR / "train" / "text_feature.xlsx",
    )
    print(x_emb.shape)
