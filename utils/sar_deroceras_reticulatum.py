# -*- coding: utf-8 -*-
"""
Multi-strategy optimized compound clustering analysis
Features: 1. Combined fingerprint features 2. Smart clustering algorithm selection 3. Multi-dimensional evaluation 4. In-depth visualization
"""

from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "dataset"
RESULTS_DIR = REPO_ROOT / "results"

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, DataStructs, rdMolDescriptors
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')
# Set the global font to Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'

def get_combined_fingerprint(mol):
    """Composite fingerprint matching SI Table S1."""
    # Morgan fingerprint (local structure)
    morgan = AllChem.GetMorganFingerprintAsBitVect(mol, radius=3, nBits=1024)
    # Atom-pair fingerprint (pairwise atom environments)
    atom_pair = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=512)
    # Topological torsion fingerprint (global structure)
    topological = rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(mol, nBits=512)
    # MACCS keys (predefined functional groups)
    maccs = AllChem.GetMACCSKeysFingerprint(mol)
    # Feature-based Morgan fingerprint (pharmacophore-like features)
    feature_morgan = AllChem.GetMorganFingerprintAsBitVect(
        mol, radius=2, nBits=512, useFeatures=True
    )

    # Manually merge the fingerprints
    def _merge_fingerprints(*fps):
        """Merge multiple ExplicitBitVect fingerprints"""
        total_bits = sum(fp.GetNumBits() for fp in fps)
        combined = DataStructs.ExplicitBitVect(total_bits)
        offset = 0
        for fp in fps:
            for bit in fp.GetOnBits():
                combined.SetBit(bit + offset)
            offset += fp.GetNumBits()
        return combined

    return _merge_fingerprints(morgan, atom_pair, topological, maccs, feature_morgan)


def calculate_similarity(i, j, fps):
    """Compute similarity in parallel"""
    return DataStructs.TanimotoSimilarity(fps[i], fps[j])


def main():
    # ===================== Parameter configuration =====================
    input_file = str(DATASET_DIR / "Deroceras reticulatum compounds analysis data.xlsx")
    output_file = str(RESULTS_DIR / "SAR" / "Deroceras reticulatum" / "Deroceras reticulatum analysis data1.xlsx")
    fingerprint_params = {
        'radius': 3,
        'nBits': 1024
    }
    dbscan_params = {
        'eps': 0.35,
        'min_samples': 3
    }

    # ===================== Data preprocessing =====================
    print("Data preprocessing...")
    df = pd.read_excel(input_file, engine='openpyxl')
    smiles_list = df['smiles'].fillna('').tolist()

    # Extract the Number column as labels for later use
    number_list = df['Number'].tolist()

    # Molecule processing and deduplication
    seen = set()
    valid_mols = []
    valid_indices = []  # Store row indices from the original data
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol:
            smi_hash = Chem.MolToSmiles(mol, isomericSmiles=True)
            if smi_hash not in seen:
                seen.add(smi_hash)
                AllChem.Compute2DCoords(mol)
                valid_mols.append(mol)
                valid_indices.append(idx)  # Record the original row index for each valid molecule
        else:
            print(f"Invalid SMILES: row {idx + 1} - {smi}")

    # ===================== Feature engineering =====================
    print("Generating combined fingerprints...")
    fps = [get_combined_fingerprint(mol) for mol in tqdm(valid_mols, desc="Generating fingerprints")]

    # ===================== Similarity computation =====================
    print("Computing similarity matrix...")
    n = len(fps)
    sim_matrix = np.eye(n)

    # Compute the upper triangle in parallel
    results = Parallel(n_jobs=-1)(
        delayed(calculate_similarity)(i, j, fps)
        for i in range(n) for j in range(i + 1, n)
    )

    # Fill the matrix
    triu_indices = np.triu_indices(n, 1)
    sim_matrix[triu_indices[0], triu_indices[1]] = results
    sim_matrix = np.maximum(sim_matrix, sim_matrix.T)  # Preserve symmetry
    distance_matrix = 1 - sim_matrix

    # ===================== Cluster analysis =====================
    print("\nClustering...")
    # Method 1: DBSCAN clustering
    db = DBSCAN(eps=dbscan_params['eps'],
                min_samples=dbscan_params['min_samples'],
                metric='precomputed')
    db_labels = db.fit_predict(distance_matrix)

    # Method 2: hierarchical clustering (automatically select the best k)
    silhouette_scores = []
    calinski_scores = []
    possible_k = range(2, min(15, len(valid_mols) - 1))

    for k in tqdm(possible_k, desc="Evaluating cluster counts"):
        model = AgglomerativeClustering(n_clusters=k,
                                        affinity='precomputed',
                                        linkage='average')
        labels = model.fit_predict(distance_matrix)
        if len(set(labels)) < 2:
            silhouette_scores.append(-1)
            calinski_scores.append(-1)
            continue

        # Compute the Calinski-Harabasz index on PCA-reduced features
        pca = PCA(n_components=10)
        reduced_features = pca.fit_transform([np.array(fp) for fp in fps])
        silhouette_scores.append(silhouette_score(distance_matrix, labels, metric='precomputed'))
        calinski_scores.append(calinski_harabasz_score(reduced_features, labels))

    # Select the best k
    best_k = possible_k[np.argmax(silhouette_scores)]
    print(f"Automatically selected best number of clusters: {best_k}")

    # Run hierarchical clustering
    agg = AgglomerativeClustering(n_clusters=best_k,
                                  affinity='precomputed',
                                  linkage='average')
    agg_labels = agg.fit_predict(distance_matrix)

    # ===================== Result evaluation =====================
    def evaluate_clustering(labels, method_name):
        """Evaluate clustering results"""
        if len(set(labels)) < 2:
            return {'silhouette': -1, 'calinski': -1}

        # Filter out noise points (DBSCAN only)
        if -1 in labels:
            valid = np.array(labels) != -1
            filtered_labels = labels[valid]
            filtered_features = [np.array(fp) for i, fp in enumerate(fps) if valid[i]]
        else:
            filtered_labels = labels
            filtered_features = [np.array(fp) for fp in fps]

        # Reduce dimensionality before computing Calinski
        pca = PCA(n_components=10)
        reduced_features = pca.fit_transform(filtered_features)

        return {
            'silhouette': silhouette_score(distance_matrix, labels, metric='precomputed'),
            'calinski': calinski_harabasz_score(reduced_features, filtered_labels)
        }

    # Evaluate both methods
    db_eval = evaluate_clustering(db_labels, "DBSCAN")
    agg_eval = evaluate_clustering(agg_labels, "Hierarchical")

    # Select the best method
    if db_eval['silhouette'] > agg_eval['silhouette']:
        best_labels = db_labels
        best_method = "DBSCAN"
    else:
        best_labels = agg_labels
        best_method = "Hierarchical"

    # ===================== Save results =====================
    df['Cluster'] = -1
    for idx, lab in zip(valid_indices, best_labels):
        df.at[idx, 'Cluster'] = lab
    df.to_excel(output_file, index=False)

    # ===================== Visualization =====================
    print("Generating visualizations...")

    # Visualization 1: PCA and metric analysis
    plt.figure(figsize=(15, 6))

    # PCA projection
    pca = PCA(n_components=2)
    projections = pca.fit_transform([np.array(fp) for fp in fps])

    plt.subplot(121)
    scatter = plt.scatter(projections[:, 0], projections[:, 1], c=best_labels,
                          cmap='viridis', alpha=0.7, edgecolors='w')
    plt.colorbar(scatter, label='Cluster')
    plt.title(f'{best_method} Clustering (PCA)')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)')

    # Silhouette score analysis
    plt.subplot(122)
    plt.plot(possible_k, silhouette_scores, 'b-o', label='Silhouette')
    plt.plot(possible_k, np.array(calinski_scores) / max(calinski_scores),
             'r--^', label='Calinski (scaled)')
    plt.axvline(x=best_k, color='k', linestyle='--')
    plt.title('Cluster Number Optimization')
    plt.xlabel('Number of clusters')
    plt.ylabel('Score')
    plt.legend()
    plt.tight_layout()
    plt.savefig(str(RESULTS_DIR / "SAR" / "Deroceras reticulatum" / "clustering_analysis.png"))
    plt.savefig(str(RESULTS_DIR / "SAR" / "Deroceras reticulatum" / "clustering_analysis.svg"))

    # Visualization 2: hierarchical cluster dendrogram (generated only when hierarchical clustering is best)
    if best_method == "Hierarchical":
        plt.figure(figsize=(15, 10))

        # Get the Number labels corresponding to the valid molecules
        cluster_numbers = [number_list[idx] for idx in valid_indices]  # Obtain the Number values through valid_indices

        linked = linkage(distance_matrix, method='average')
        # Use cluster_numbers as the labels parameter of the dendrogram and add an x-axis label
        dendrogram(linked, orientation='top', labels=cluster_numbers, leaf_rotation=90)  # Add leaf_rotation to avoid overlapping labels
        plt.xlabel("Compound Number")  # Added x-axis label
        plt.ylabel("Distance")  # Added y-axis label (distance metric of hierarchical clustering)
        plt.title(f"Hierarchical Cluster Dendrogram (Silhouette={agg_eval['silhouette']:.2f})")
        plt.savefig(str(RESULTS_DIR / "SAR" / "Deroceras reticulatum" / "dendrogram.png"))
        plt.savefig(str(RESULTS_DIR / "SAR" / "Deroceras reticulatum" / "dendrogram.svg"))

        # Visualization 3: molecular structure display (noise points handled)
    unique_labels = np.unique(best_labels)
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)

    # Filter out noise points
    valid_labels = [lab for lab in best_labels if lab != -1]
    valid_mols_filtered = [mol for mol, lab in zip(valid_mols, best_labels) if lab != -1]

    # Create the visualization layout
    fig, axes = plt.subplots(n_clusters, 1, figsize=(15, 5 * n_clusters))
    if n_clusters == 1:
        axes = [axes]  # Handle the single-subplot case

    for i, cluster_id in enumerate(unique_labels):
        if cluster_id == -1:
            continue  # Skip noise points

        members = np.where(best_labels == cluster_id)[0]
        # Get each molecule's Number in the original data (convert to string for compatibility)
        member_numbers = [str(number_list[valid_indices[member]]) for member in members[:10]]
        mols = [valid_mols[member] for member in members[:10]]  # Show at most 10 molecules per cluster

        # Compute within-cluster statistics
        intra_dists = distance_matrix[np.ix_(members, members)]
        np.fill_diagonal(intra_dists, np.nan)
        stats = {
            'count': len(members),
            'avg_sim': 1 - np.nanmean(intra_dists),
            'min_sim': 1 - np.nanmax(intra_dists),
            'max_sim': 1 - np.nanmin(intra_dists)
        }

        # Draw molecules with Number labels (use the legends parameter, which must be a list of strings)
        img = Draw.MolsToGridImage(
            mols,
            molsPerRow=5,
            subImgSize=(200, 200),
            legends=member_numbers  # Key change: use the legends parameter and ensure strings
        )
        axes[i].imshow(img)
        axes[i].axis('off')
        axes[i].set_title(
            f"Cluster {cluster_id} | molecular number: {stats['count']} | "
            f"Average similarity: {stats['avg_sim']:.2f} | "
            f"Range: {stats['min_sim']:.2f}-{stats['max_sim']:.2f}"
        )

    plt.tight_layout()
    plt.savefig(str(RESULTS_DIR / "SAR" / "Deroceras reticulatum" / "cluster_structures.png"))
    plt.savefig(str(RESULTS_DIR / "SAR" / "Deroceras reticulatum" / "cluster_structures.svg"))

    # ===================== Results report =====================
    print("\n===== Clustering Report =====")
    print(f"Valid molecules: {len(valid_mols)}")
    print(f"Best method: {best_method}")
    print(f"Silhouette score: {max(db_eval['silhouette'], agg_eval['silhouette']):.3f}")
    print(f"Calinski-Harabasz index: {max(db_eval['calinski'], agg_eval['calinski']):.1f}")

    if best_method == "DBSCAN":
        noise_points = list(best_labels).count(-1)
        print(f"Clusters identified: {n_clusters} (including {noise_points} noise points)")
    else:
        print(f"Number of clusters: {best_k}")


if __name__ == "__main__":
    main()
