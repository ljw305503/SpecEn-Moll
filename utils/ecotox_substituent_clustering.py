# -*- coding: utf-8 -*-
"""
Compound clustering analysis based on multi-strategy optimisation - enhanced version (final fixed release)
Features: 1. combined fingerprint feature enhancement; 2. multi-level clustering strategy; 3. dynamic clustering optimisation; 4. advanced visualisation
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
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from tqdm import tqdm
import warnings
import seaborn as sns
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')
# Set the global font to Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'
sns.set_style("whitegrid")


def safe_get_fingerprint(mol, fp_func, name, **kwargs):
    """Safely compute a molecular fingerprint with error handling"""
    try:
        return fp_func(mol, **kwargs)
    except Exception as e:
        smi = Chem.MolToSmiles(mol) if mol else "Invalid Molecule"
        logger.warning(f"Failed to generate {name} fingerprint (molecule: {smi}): {str(e)}")
        return None


def get_combined_fingerprint(mol):
    """Build a robust combined molecular fingerprint - enhanced error handling"""
    if not mol:
        return None

    try:
        # Morgan fingerprint (local structure)
        morgan = safe_get_fingerprint(mol, AllChem.GetMorganFingerprintAsBitVect, "Morgan", radius=3, nBits=1024)

        # Topological fingerprints (global structure)
        atom_pair = safe_get_fingerprint(mol, rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect, "AtomPair",
                                         nBits=512)
        topological = safe_get_fingerprint(mol, rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect,
                                           "Topological", nBits=512)

        # MACCS keys (predefined functional groups)
        maccs = safe_get_fingerprint(mol, AllChem.GetMACCSKeysFingerprint, "MACCS")

        # Atom feature fingerprint
        feature_fp = safe_get_fingerprint(mol, AllChem.GetMorganFingerprintAsBitVect, "Feature", radius=2, nBits=512,
                                          useFeatures=True)

        # Drop fingerprints that are None
        fps = [fp for fp in [morgan, atom_pair, topological, maccs, feature_fp] if fp is not None]

        if not fps:
            logger.warning(f"All fingerprints failed to generate: {Chem.MolToSmiles(mol)}")
            return None

        # Merge the fingerprints manually
        total_bits = sum(fp.GetNumBits() for fp in fps)
        combined = DataStructs.ExplicitBitVect(total_bits)
        offset = 0
        for fp in fps:
            for bit in fp.GetOnBits():
                combined.SetBit(bit + offset)
            offset += fp.GetNumBits()

        return combined
    except Exception as e:
        smi = Chem.MolToSmiles(mol) if mol else "Invalid Molecule"
        logger.error(f"Combined fingerprint generation failed: {smi} - {str(e)}")
        return None


def calculate_similarity(i, j, fps):
    """Compute similarity in parallel"""
    try:
        return DataStructs.TanimotoSimilarity(fps[i], fps[j])
    except Exception as e:
        logger.warning(f"Similarity computation failed ({i}-{j}): {str(e)}")
        return 0.0  # default to the lowest similarity


def multi_level_clustering(molecules, labels, min_cluster_size=10):
    """
    Multi-level clustering strategy - secondary clustering of large clusters (with error handling)
    """
    final_labels = np.full(len(labels), -1, dtype=int)
    cluster_counter = 0

    for cluster_id in np.unique(labels):
        if cluster_id == -1:  # skip noise points
            noise_indices = np.where(labels == cluster_id)[0]
            final_labels[noise_indices] = -1
            continue

        cluster_indices = np.where(labels == cluster_id)[0]
        cluster_size = len(cluster_indices)

        # Small clusters keep the original label
        if cluster_size < min_cluster_size:
            final_labels[cluster_indices] = cluster_counter
            cluster_counter += 1
            continue

        try:
            logger.info(f"Running secondary clustering on cluster {cluster_id} (size: {cluster_size})...")
            # Retrieve the molecules in the large cluster
            sub_molecules = [molecules[i] for i in cluster_indices]

            # Generate fingerprints for the sub-clusters
            sub_fps = []
            for mol in sub_molecules:
                fp = get_combined_fingerprint(mol)
                if fp:
                    sub_fps.append(fp)

            # Ensure there are at least two valid fingerprints
            if len(sub_fps) < 2:
                logger.warning(f"Sub-cluster {cluster_id} has only {len(sub_fps)} valid fingerprints; skipping secondary clustering")
                final_labels[cluster_indices] = cluster_counter
                cluster_counter += 1
                continue

            # Compute the sub-distance matrix
            n_sub = len(sub_fps)
            sub_dist_matrix = np.eye(n_sub)

            # Create all index pairs
            indices = []
            for i in range(n_sub):
                for j in range(i + 1, n_sub):
                    indices.append((i, j))

            # Compute similarities in parallel
            sub_results = Parallel(n_jobs=-1)(
                delayed(calculate_similarity)(i, j, sub_fps) for i, j in indices
            )

            # Fill the matrix
            for idx, (i, j) in enumerate(indices):
                sub_dist_matrix[i, j] = 1 - sub_results[idx]
                sub_dist_matrix[j, i] = 1 - sub_results[idx]

            # Determine the number of sub-clusters
            max_sub_clusters = min(8, max(3, cluster_size // 10))
            sub_k = max(3, min(max_sub_clusters, cluster_size // 15))
            logger.info(f"Using {sub_k} sub-clusters for cluster {cluster_id}")

            # Run hierarchical sub-clustering
            sub_agg = AgglomerativeClustering(
                n_clusters=sub_k,
                affinity='precomputed',
                linkage='average'
            )
            sub_labels = sub_agg.fit_predict(sub_dist_matrix)

            # Map the sub-cluster labels
            for idx, sub_label in enumerate(sub_labels):
                original_idx = cluster_indices[idx]
                final_labels[original_idx] = cluster_counter + sub_label

            cluster_counter += sub_k
        except Exception as e:
            logger.error(f"Secondary clustering of cluster {cluster_id} failed: {str(e)}")
            # Fallback: split the current cluster into simple groups
            for idx, j in enumerate(cluster_indices):
                final_labels[j] = cluster_counter + (idx % 3)  # simply split into 3 groups
            cluster_counter += 3

    logger.info(f"Multi-level clustering complete! Total clusters: {cluster_counter}")
    return final_labels


def evaluate_clustering(distance_matrix, fps, labels, method_name=""):
    """Evaluate clustering results - enhanced error handling"""
    if labels is None or len(set(labels)) < 2:
        logger.warning("Not enough cluster labels to evaluate")
        return {'silhouette': -1, 'calinski': -1}

    # Handle noise points
    if -1 in labels:
        valid_indices = np.array(labels) != -1
        filtered_labels = labels[valid_indices]
        if len(filtered_labels) == 0:
            logger.warning("No valid labels; cannot evaluate")
            return {'silhouette': -1, 'calinski': -1}
    else:
        filtered_labels = labels

    results = {'silhouette': -1, 'calinski': -1}

    # Silhouette score evaluation
    try:
        # Ensure there is more than one cluster
        if len(set(filtered_labels)) > 1:
            results['silhouette'] = silhouette_score(
                distance_matrix, labels, metric='precomputed'
            )
        else:
            logger.warning("Silhouette evaluation skipped: only one cluster")
    except Exception as e:
        logger.error(f"Silhouette evaluation failed: {str(e)}")

    # Calinski-Harabasz index evaluation
    try:
        valid_features = [np.array(fp) for i, fp in enumerate(fps) if labels[i] != -1]
        if len(valid_features) > 0 and len(set(filtered_labels)) > 1:
            n_components = min(50, len(valid_features) - 1)
            if n_components > 0:
                pca = PCA(n_components=n_components)
                reduced_features = pca.fit_transform(valid_features)
                results['calinski'] = calinski_harabasz_score(
                    reduced_features, filtered_labels
                )
    except Exception as e:
        logger.error(f"Calinski-Harabasz evaluation failed: {str(e)}")

    return results


def plot_cluster_structure(molecules, labels, number_list, valid_indices, title_prefix=""):
    """Draw molecular structures per cluster - enhanced layout and information display (with error handling)"""
    if not molecules or labels is None:
        logger.warning("No valid molecules or labels; cannot draw structures")
        return None

    # Collect the non-noise cluster labels
    non_noise_labels = np.unique(labels)
    non_noise_labels = [lab for lab in non_noise_labels if lab != -1]  # filter out noise labels

    if len(non_noise_labels) == 0:
        logger.warning("No clustering results to display (all points are noise)")
        return None

    # Count the molecules in each cluster
    cluster_sizes = {}
    for cluster_id in non_noise_labels:
        members = np.where(labels == cluster_id)[0]
        cluster_sizes[cluster_id] = len(members)

    # Sort by molecule count (descending)
    sorted_clusters = sorted(cluster_sizes.items(), key=lambda x: x[1], reverse=True)

    # Keep at most the eight largest clusters
    top_n = min(8, len(sorted_clusters))
    top_clusters = [cluster_id for cluster_id, size in sorted_clusters[:top_n]]

    logger.info(f"Displaying the {top_n} largest clusters (out of {len(non_noise_labels)} clusters)")

    # Create the visualisation layout
    n_rows = (top_n + 1) // 2  # at most two clusters per row
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 5 * n_rows))
    axes_flat = axes.flatten() if n_rows > 1 else [axes]

    # Iterate over the top_n clusters
    for i, cluster_id in enumerate(top_clusters):
        ax = axes_flat[i]
        members = np.where(labels == cluster_id)[0]

        # Collect valid molecules and their numbers
        mols_to_draw = []
        numbers_to_draw = []
        num_skipped = 0

        # Ensure members is a valid index list
        if not members.size:
            logger.warning(f"Cluster {cluster_id} has no valid molecule indices")
            continue

        for cluster_idx in members[:10]:  # show at most 10 per cluster
            try:
                # Ensure cluster_idx is within the valid molecule range
                if cluster_idx < len(molecules):
                    mol = molecules[cluster_idx]
                    # Check the ranges of valid_indices and number_list
                    if cluster_idx < len(valid_indices):
                        original_idx = valid_indices[cluster_idx]
                        if original_idx < len(number_list):
                            if mol:
                                mols_to_draw.append(mol)
                                numbers_to_draw.append(str(number_list[original_idx]))
                        else:
                            num_skipped += 1
                    else:
                        num_skipped += 1
                else:
                    num_skipped += 1
            except Exception as e:
                logger.warning(f"Error while drawing molecule: {str(e)}")
                num_skipped += 1

        if num_skipped > 0:
            logger.warning(f"Skipped {num_skipped} molecules in cluster {cluster_id}")

        if not mols_to_draw:
            logger.warning(f"No valid molecules to display for cluster {cluster_id}")
            ax.axis('off')
            ax.set_title(f"Cluster {cluster_id} | No valid molecules")
            continue

        try:
            # Determine the grid dimensions for drawing
            num_mols = len(mols_to_draw)
            mols_per_row = min(5, num_mols) if num_mols > 0 else 5

            # Draw molecules with their Number labels
            img = Draw.MolsToGridImage(
                mols_to_draw,
                molsPerRow=mols_per_row,
                subImgSize=(200, 200),
                legends=numbers_to_draw,
                returnPNG=False
            )

            ax.imshow(img)
            ax.axis('off')
            ax.set_title(f"Cluster {cluster_id} | Molecules: {len(members)}")
        except Exception as e:
            logger.error(f"Failed to draw structures for cluster {cluster_id}: {str(e)}")
            ax.axis('off')
            ax.set_title(f"Cluster {cluster_id} | Drawing failed")

    # Hide the remaining empty subplots
    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].axis('off')

    plt.suptitle(f"{title_prefix} cluster structures - top {top_n} clusters", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def extract_top_clusters_to_excel():
    """
    Extract the three largest clusters and save each as a separate Excel file.
    This function should be called after main() has finished.
    """
    # Use the same file paths as the main program
    input_file = str(RESULTS_DIR / "safe" / "safe1-2.xlsx")  # clustering results file
    output_prefix = str(RESULTS_DIR / "safe" / "safe1_top_cluster")

    try:
        # Read the clustering results
        df = pd.read_excel(input_file, engine='openpyxl')

        # Keep only valid molecules (Cluster >= 0)
        valid_df = df[df['Cluster'] >= 0].copy()

        if valid_df.empty:
            logger.warning("No valid clustered molecules found")
            return

        # Count the molecules in each cluster
        cluster_counts = valid_df['Cluster'].value_counts().sort_values(ascending=False)

        logger.info("Molecule count per cluster:")
        for cluster_id, count in cluster_counts.items():
            logger.info(f"Cluster {cluster_id}: {count} molecules")

        # Take the three largest clusters
        top_clusters = cluster_counts.head(3).index.tolist()

        logger.info(f"Three largest clusters: {top_clusters}")

        # Create a separate file for each top cluster
        for i, cluster_id in enumerate(top_clusters, 1):
            # Extract the molecules of the current cluster
            cluster_df = valid_df[valid_df['Cluster'] == cluster_id].copy()

            # Sort by Number (optional)
            cluster_df = cluster_df.sort_values('Number')

            # Build the output filename
            output_file = f"{output_prefix}_{i}_cluster{cluster_id}.xlsx"

            # Save to Excel
            cluster_df.to_excel(output_file, index=False)

            logger.info(f"Cluster {cluster_id} (rank {i}) saved: {output_file}")
            logger.info(f"  Contains {len(cluster_df)} molecules")

            # Show the Numbers of the first few molecules as examples
            sample_numbers = cluster_df['Number'].head(5).tolist()
            logger.info(f"  Example molecule numbers: {sample_numbers}")

        # Also save a summary file covering all three top clusters
        summary_dfs = []
        for i, cluster_id in enumerate(top_clusters, 1):
            cluster_df = valid_df[valid_df['Cluster'] == cluster_id].copy()
            cluster_df.insert(0, 'Rank', i)  # add a rank column
            summary_dfs.append(cluster_df)

        if summary_dfs:
            summary_df = pd.concat(summary_dfs, ignore_index=True)
            summary_file = f"{output_prefix}_summary_top3.xlsx"
            summary_df.to_excel(summary_file, index=False)
            logger.info(f"Top-3 cluster summary file saved: {summary_file}")

        # Build the statistics report
        stats_report = {
            'Total valid molecules': len(valid_df),
            'Total clusters': len(cluster_counts),
            'Molecules in top 3 clusters': sum(cluster_counts.head(3)),
            'Share of top 3 clusters': f"{sum(cluster_counts.head(3)) / len(valid_df) * 100:.1f}%"
        }

        logger.info("=== Extraction statistics ===")
        for key, value in stats_report.items():
            logger.info(f"{key}: {value}")

    except Exception as e:
        logger.error(f"Failed to extract the top 3 clusters: {str(e)}")



def main():
    # ===================== Configuration =====================
    input_file = str(RESULTS_DIR / "safe" / "safe1-1.xlsx")
    output_file = str(RESULTS_DIR / "safe" / "safe1-2.xlsx")
    output_prefix = str(RESULTS_DIR / "safe" / "safe1_optimized")

    # ===================== Data pre-processing =====================
    logger.info("Pre-processing data...")
    try:
        df = pd.read_excel(input_file, engine='openpyxl')
        smiles_list = df['SMILES'].fillna('').tolist()

        # Extract the Number column for later labelling
        number_list = df['Number'].tolist()

        logger.info(f"Loaded successfully! Total records: {len(smiles_list)}")
    except Exception as e:
        logger.error(f"Failed to read the Excel file: {str(e)}")
        return

    # Molecule processing and de-duplication
    seen = set()
    valid_mols = []
    valid_indices = []  # row indices in the original data
    invalid_indices = []  # indices of invalid molecules

    for idx, smi in enumerate(smiles_list):
        if not smi or pd.isna(smi):
            invalid_indices.append(idx)
            logger.warning(f"Empty SMILES: row {idx + 1}")
            continue

        try:
            mol = Chem.MolFromSmiles(smi)
            if not mol:
                invalid_indices.append(idx)
                logger.warning(f"Invalid SMILES: row {idx + 1} - {smi}")
                continue

            smi_hash = Chem.MolToSmiles(mol, isomericSmiles=True)
            if smi_hash in seen:
                logger.info(f"Skipping duplicate molecule: row {idx + 1} - {smi_hash}")
                continue

            seen.add(smi_hash)
            valid_mols.append(mol)
            valid_indices.append(idx)
            logger.debug(f"Valid molecule: row {idx + 1} - {smi_hash}")

        except Exception as e:
            invalid_indices.append(idx)
            logger.error(f"Error processing SMILES: row {idx + 1} - {smi} ({str(e)})")

    logger.info(f"Valid molecules: {len(valid_mols)} | Invalid molecules: {len(invalid_indices)}")

    if len(valid_mols) == 0:
        logger.error("No valid molecules available for analysis! Exiting.")
        return

    # ===================== Feature engineering =====================
    logger.info("Generating robust combined fingerprints...")
    fps = []
    failed_fps = 0

    for mol in tqdm(valid_mols, desc="Generating fingerprints"):
        fp = get_combined_fingerprint(mol)
        if fp:
            fps.append(fp)
        else:
            fps.append(None)
            failed_fps += 1

    # Drop molecules whose fingerprint generation failed
    original_count = len(valid_mols)
    valid_fps = [fp for fp in fps if fp is not None]
    valid_mols = [mol for mol, fp in zip(valid_mols, fps) if fp is not None]
    valid_indices = [idx for idx, fp in zip(valid_indices, fps) if fp is not None]
    fps = valid_fps

    removed_count = original_count - len(valid_mols)
    logger.info(f"Fingerprint generation complete! Success: {len(valid_mols)} | Failed: {removed_count} | Total input: {original_count}")

    if len(valid_mols) < 2:
        logger.error(f"Too few valid molecules ({len(valid_mols)}) for clustering; at least 2 are required.")
        return

    # ===================== Similarity computation =====================
    logger.info("Computing the similarity matrix...")
    n = len(fps)
    distance_matrix = np.zeros((n, n))

    # Create all index pairs
    indices = []
    for i in range(n):
        for j in range(i + 1, n):
            indices.append((i, j))

    total_pairs = len(indices)
    logger.info(f"Computing similarity for {total_pairs} molecule pairs...")

    # Compute similarities in parallel with a progress bar
    try:
        with tqdm(total=total_pairs, desc="Computing similarities") as pbar:
            results = Parallel(n_jobs=-1, backend="threading")(
                delayed(calculate_similarity)(i, j, fps) for i, j in indices
            )
            pbar.update(total_pairs)
    except Exception as e:
        logger.error(f"Parallel computation failed: {str(e)}")
        logger.info("Falling back to single-threaded computation...")
        results = []
        for i, j in tqdm(indices, desc="Computing similarities (single thread)"):
            results.append(calculate_similarity(i, j, fps))

    # Fill the matrix
    for idx, (i, j) in enumerate(indices):
        distance_matrix[i, j] = 1 - results[idx]
        distance_matrix[j, i] = 1 - results[idx]

    # Set the diagonal to zero
    np.fill_diagonal(distance_matrix, 0)

    logger.info("Similarity matrix complete!")

    # ===================== Clustering analysis =====================
    logger.info("\nStarting clustering analysis...")

    # Method 1: DBSCAN clustering
    try:
        db = DBSCAN(eps=0.4,  # slightly increase eps
                    min_samples=2,
                    metric='precomputed')
        db_labels = db.fit_predict(distance_matrix)
        logger.info(f"DBSCAN clustering complete! Clusters: {len(np.unique(db_labels))}")
    except Exception as e:
        logger.error(f"DBSCAN clustering failed: {str(e)}")
        db_labels = np.zeros(len(valid_mols))  # assign every point to cluster 0

    # Method 2: hierarchical clustering
    min_clusters = min(5, max(2, len(valid_mols) // 20))
    max_clusters = min(30, len(valid_mols) // 3)
    possible_k = list(range(min_clusters, max_clusters + 1))
    logger.info(f"Evaluating cluster counts from {min_clusters} to {max_clusters}")

    silhouette_scores = []
    calinski_scores = []
    combined_scores = []

    for k in possible_k:
        try:
            logger.debug(f"Evaluating k={k}")
            model = AgglomerativeClustering(n_clusters=k,
                                            affinity='precomputed',
                                            linkage='average')
            labels = model.fit_predict(distance_matrix)

            eval_result = evaluate_clustering(distance_matrix, fps, labels)
            sil = eval_result['silhouette']
            cal = eval_result['calinski']

            silhouette_scores.append(sil)
            calinski_scores.append(cal)

            # Combined score
            quality = 0.7 * (sil if sil > 0 else 0) + 0.3 * (cal / 1000 if cal > 0 else 0)
            size_factor = min(1.0, k / 20)
            combined = quality * size_factor
            combined_scores.append(combined)
        except Exception as e:
            logger.warning(f"Clustering evaluation failed for k={k}: {str(e)}")
            silhouette_scores.append(-1)
            calinski_scores.append(-1)
            combined_scores.append(-1)

    # Select the best k
    try:
        # Discard invalid scores
        valid_indices_scores = [i for i, score in enumerate(combined_scores) if score > 0]
        if not valid_indices_scores:
            best_idx = 0
        else:
            best_idx = valid_indices_scores[np.argmax([combined_scores[i] for i in valid_indices_scores])]

        best_k = possible_k[best_idx]
        logger.info(f"Optimal cluster count: {best_k} (silhouette: {silhouette_scores[best_idx]:.3f}, "
                    f"Calinski: {calinski_scores[best_idx] if calinski_scores[best_idx] > 0 else 'N/A'})")
    except Exception as e:
        logger.error(f"Failed to select the best k: {str(e)}. Using default k=5")
        best_k = 5

    # Run hierarchical clustering
    try:
        agg = AgglomerativeClustering(n_clusters=best_k,
                                      affinity='precomputed',
                                      linkage='average')
        agg_labels = agg.fit_predict(distance_matrix)
        logger.info(f"Hierarchical clustering complete! Labels: {np.unique(agg_labels)}")
    except Exception as e:
        logger.error(f"Hierarchical clustering failed: {str(e)}. Using DBSCAN results")
        agg_labels = db_labels

    # ===================== Select the best clustering method =====================
    # Evaluate both methods
    db_eval = evaluate_clustering(distance_matrix, fps, db_labels, "DBSCAN")
    agg_eval = evaluate_clustering(distance_matrix, fps, agg_labels, "Hierarchical")

    # Pick the better method
    if db_eval['silhouette'] > agg_eval['silhouette']:
        best_labels = db_labels
        best_method = "DBSCAN"
    else:
        best_labels = agg_labels
        best_method = "Hierarchical"

    logger.info(f"Best clustering method: {best_method}")

    # ===================== Multi-level clustering =====================
    logger.info("Applying the multi-level clustering strategy...")
    min_cluster_size = max(3, len(valid_mols) // 30)
    try:
        final_labels = multi_level_clustering(valid_mols, best_labels, min_cluster_size)
    except Exception as e:
        logger.error(f"Multi-level clustering failed: {str(e)}. Using the original clustering")
        final_labels = best_labels

    # Ensure labels are integers starting from 0
    try:
        unique_labels = np.unique(final_labels)
        label_map = {label: idx for idx, label in enumerate(unique_labels)}
        label_map[-1] = -1
        final_labels = np.array([label_map[l] for l in final_labels])
    except Exception as e:
        logger.error(f"Re-labelling failed: {str(e)}")

    # Evaluate the final clustering
    final_eval = evaluate_clustering(distance_matrix, fps, final_labels, "final clustering")
    logger.info(f"Final clustering evaluation: silhouette = {final_eval['silhouette']:.3f}, "
                f"Calinski-Harabasz index = {final_eval['calinski'] if final_eval['calinski'] > 0 else 'N/A'}")

    # ===================== Save results =====================
    # Map the clustering results back to the original data frame
    df['Cluster'] = -1  # initialise to -1
    df['Valid'] = True  # add a validity flag column

    # Mark valid molecules
    for idx, lab in zip(valid_indices, final_labels):
        df.at[idx, 'Cluster'] = lab
        df.at[idx, 'Valid'] = True

    # Mark invalid molecules
    for idx in invalid_indices:
        df.at[idx, 'Cluster'] = -2  # -2 marks invalid molecules
        df.at[idx, 'Valid'] = False

    # Save the results
    try:
        df.to_excel(output_file, index=False)
        logger.info(f"Results saved: {output_file}")
    except Exception as e:
        logger.error(f"Failed to save the Excel file: {str(e)}")

    # Save the cluster summary
    cluster_ids = np.unique(final_labels)
    cluster_ids = cluster_ids[cluster_ids != -1]  # exclude noise points
    cluster_summary = []

    for cluster_id in cluster_ids:
        members = np.where(final_labels == cluster_id)[0]

        sample_numbers = []
        # Safely collect representative molecule numbers
        for member in members[:100]:  # up to 100 molecules
            # Check that the index is valid
            if member < len(valid_indices):
                original_idx = valid_indices[member]
                # Check that the row index is in range
                if original_idx < len(number_list):
                    sample_numbers.append(str(number_list[original_idx]))

        # Mean intra-cluster distance
        avg_distance = 0
        if len(members) > 1:
            try:
                intra_indices = np.ix_(members, members)
                intra_dists = distance_matrix[intra_indices]
                np.fill_diagonal(intra_dists, np.nan)
                avg_distance = np.nanmean(intra_dists)
            except Exception as e:
                logger.warning(f"Failed to compute the mean distance of cluster {cluster_id}: {str(e)}")
                avg_distance = -1

        # Join the sample numbers into a string
        sample_str = ", ".join(sample_numbers)
        if len(members) > 5:
            sample_str += "..."  # ellipsis indicates more molecules

        cluster_summary.append({
            'Cluster ID': cluster_id,
            'Molecule count': len(members),
            'Mean distance': avg_distance,
            'Representative molecules': sample_str
        })

    cluster_df = pd.DataFrame(cluster_summary)
    try:
        cluster_df.to_excel(f"{output_prefix}_cluster_summary.xlsx", index=False)
        logger.info(f"Cluster summary saved")
    except Exception as e:
        logger.error(f"Failed to save the cluster summary: {str(e)}")

    # ===================== Visualisation =====================
    logger.info("Generating advanced visualisations...")

    try:
        # PCA projection
        pca = PCA(n_components=2)
        projections = pca.fit_transform([np.array(fp) for fp in fps])

        # Create the figure
        fig, axs = plt.subplots(2, 2, figsize=(16, 12))
        plt.suptitle("Compound clustering analysis results", fontsize=16) # compound clustering analysis results

        # PCA projection plot
        scatter1 = axs[0, 0].scatter(projections[:, 0], projections[:, 1],
                                     c=final_labels, cmap='viridis', alpha=0.7,
                                     edgecolors='w', s=40)
        plt.colorbar(scatter1, ax=axs[0, 0])
        axs[0, 0].set_title('PCA')
        axs[0, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)')
        axs[0, 0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)')

        # Cluster size distribution
        cluster_sizes = [np.sum(final_labels == i) for i in np.unique(final_labels) if i != -1]

        cluster_ids = np.unique(final_labels)

        # ===== Save the cluster size distribution as a separate vector figure =====
        # Create a separate figure for the standalone output
        fig_size_dist = plt.figure(figsize=(10, 7))
        ax_size = fig_size_dist.add_subplot(111)

        if cluster_sizes:
            # Sorted indices
            sorted_idx = np.argsort(cluster_sizes)[::-1]
            sorted_sizes = np.array(cluster_sizes)[sorted_idx]

            # Main figure content stays unchanged
            bar_plot = axs[0, 1].bar(range(len(cluster_sizes)), sorted_sizes, color='teal')
            axs[0, 1].set_title('Cluster size distribution')  # Cluster size distribution
            axs[0, 1].set_xlabel('Cluster rank')  # cluster rank
            axs[0, 1].set_ylabel('Number of molecules')  # number of molecules
            axs[0, 1].set_yscale('log')

            # Standalone vector figure
            bar_dist = ax_size.bar(range(len(sorted_sizes)), sorted_sizes, color='teal', edgecolor='white')

            # Add value labels (clearer on a log scale)
            for i, b in enumerate(bar_dist):
                ax_size.text(b.get_x() + b.get_width() / 2, b.get_height() * 0.9,
                             f'{int(b.get_height())}', ha='center', color='white', fontsize=9)

            ax_size.set_title(f'Cluster Size Distribution (Total Clusters: {len(cluster_sizes)})', fontsize=14)
            ax_size.set_xlabel('Cluster Rank', fontsize=12)
            ax_size.set_ylabel('Number of Molecules', fontsize=12)
            ax_size.grid(True, linestyle='--', alpha=0.5)
            fig_size_dist.tight_layout()

            # Save the standalone vector figure
            fig_size_dist.savefig(f"{output_prefix}_cluster_distribution.svg")
            fig_size_dist.savefig(f"{output_prefix}_cluster_distribution.pdf")
            plt.close(fig_size_dist)
            logger.info(f"Cluster size distribution vector figure saved separately: {output_prefix}_cluster_distribution.*")

        else:
            axs[0, 1].text(0.5, 0.5, 'No valid clusters', ha='center', va='center')  # no valid clusters
            axs[0, 1].set_title('Cluster size distribution')  # Cluster size distribution

        # Evaluation metrics plot
        if possible_k and combined_scores:
            axs[1, 0].plot(possible_k, silhouette_scores, 'b-o', label='contour coefficient') # silhouette coefficient
            if any(score > 0 for score in calinski_scores):
                axs[1, 0].plot(possible_k, np.array(calinski_scores) / max(cal for cal in calinski_scores if cal > 0),
                               'r--^', label='Calinski')  # (normalised)
            if any(score > 0 for score in combined_scores):
                axs[1, 0].plot(possible_k,
                               np.array(combined_scores) / max(comb for comb in combined_scores if comb > 0),
                               'g-s', label='Overall score')  # overall score
            axs[1, 0].axvline(x=best_k, color='k', linestyle='--', label=f'Best K={best_k}')  #
            axs[1, 0].set_title('Cluster number optimisation')  # cluster-count optimisation
            axs[1, 0].set_xlabel('Cluster number')  # cluster count
            axs[1, 0].set_ylabel('normalised score')  # normalised score
            axs[1, 0].legend()
        else:
            axs[1, 0].text(0.5, 0.5, 'Insufficient assessment data', ha='center', va='center')  # insufficient assessment data
            axs[1, 0].set_title('Cluster number optimisation')  # cluster-count optimisation

        # Placeholder for molecular structures or notes
        axs[1, 1].text(0.5, 0.5, 'See separate file for detailed molecular structure.',
                       ha='center', va='center', fontsize=12)  # see the separate file for detailed molecular structures
        axs[1, 1].set_title('Molecular structure display')  # molecular structure display

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(f"{output_prefix}_overview.png", dpi=1200)
        plt.savefig(f"{output_prefix}_overview.svg")
        plt.savefig(f"{output_prefix}_overview.pdf")
        plt.close()
        logger.info("Overall overview diagram generated successfully")   # overall overview diagram generated successfully
    except Exception as e:
        logger.error(f"Visualisation generation failed: {str(e)}")   # visualisation generation failed

    # Molecular structure display (cluster overview)
    try:
        structure_fig = plot_cluster_structure(
            valid_mols, final_labels, number_list, valid_indices, "Optimised"
        )   # optimised
        if structure_fig:
            structure_fig.savefig(f"{output_prefix}_cluster_structures.png", dpi=300)
            structure_fig.savefig(f"{output_prefix}_cluster_structures.svg")
            plt.close(structure_fig)
            logger.info("Cluster structure overview diagram generated successfully")   # cluster structure overview diagram generated successfully
    except Exception as e:
        logger.error(f"Molecular structure overview diagram generation failed: {str(e)}")  # molecular structure overview diagram generation failed

    # Generate a separate structure figure for each cluster
    try:
        logger.info("Generating detailed structure figures for each cluster...")

        # Collect all cluster IDs (excluding noise)
        cluster_ids = np.unique(final_labels)
        cluster_ids = [cid for cid in cluster_ids if cid != -1]

        for cluster_id in cluster_ids:
            # Molecule indices in the current cluster
            members = np.where(final_labels == cluster_id)[0]

            # Molecules and labels to draw
            mols_to_draw = []
            numbers_to_draw = []

            # Show at most 50 molecules to keep the image size manageable
            max_display = min(50, len(members))

            for i, idx in enumerate(members[:max_display]):
                try:
                    # Retrieve the original molecule and its number
                    if idx < len(valid_mols):
                        mol = valid_mols[idx]
                        if mol:
                            mols_to_draw.append(mol)

                            # Row index in the original data
                            if idx < len(valid_indices):
                                orig_idx = valid_indices[idx]
                                if orig_idx < len(number_list):
                                    numbers_to_draw.append(f"{number_list[orig_idx]}")
                                else:
                                    numbers_to_draw.append(f"M{idx}")
                            else:
                                numbers_to_draw.append(f"M{idx}")
                except Exception as e:
                    logger.warning(f"Failed to process molecules in cluster {cluster_id}: {str(e)}")

            if not mols_to_draw:
                logger.warning(f"No valid molecules to display for cluster {cluster_id}")
                continue

            # Molecules per row
            mols_per_row = min(5, len(mols_to_draw))

            # Row count and figure height
            n_rows = (len(mols_to_draw) + mols_per_row - 1) // mols_per_row
            fig_height = max(4, n_rows * 2.5)  # 2.5 inches per row

            try:
                # Create the figure for a single cluster
                fig = plt.figure(figsize=(15, fig_height))
                # Draw the molecule grid
                img = Draw.MolsToGridImage(
                    mols_to_draw,
                    molsPerRow=mols_per_row,
                    subImgSize=(300, 300),
                    legends=numbers_to_draw,
                    returnPNG=False
                )

                # Show cluster information on the image
                plt.imshow(img)
                plt.axis('off')
                plt.title(f"Clustering {cluster_id} | Number of molecules: {len(members)}", fontsize=16)
                plt.tight_layout()

                # Save the figure for this cluster
                fig.savefig(f"{output_prefix}_cluster{cluster_id}_structures.png", dpi=300)
                fig.savefig(f"{output_prefix}_cluster{cluster_id}_structures.svg")
                plt.close(fig)
                logger.info(f"Clustering {cluster_id} Structure diagram saved successfully")
            except Exception as e:
                logger.error(f"Clustering {cluster_id} Structure diagram generation failed: {str(e)}")

    except Exception as e:
        logger.error(f"Failed to generate the structure figure for each cluster: {str(e)}")

    # ===================== Final report =====================
    valid_clusters = [lab for lab in final_labels if lab != -1]
    n_clusters = len(np.unique(valid_clusters)) if valid_clusters else 0
    noise_count = np.sum([lab == -1 for lab in final_labels]) if final_labels is not None else 0

    logger.info("\n===== Clustering analysis completion report =====")
    logger.info(f"Input file: {input_file}")
    logger.info(f"Output file: {output_file}")
    logger.info(f"Total molecules: {len(smiles_list)}")
    logger.info(f"Valid molecules: {len(valid_mols)}")
    logger.info(f"Final cluster count: {n_clusters}")
    logger.info(f"Noise points: {noise_count}")
    logger.info(f"Mean silhouette score: {final_eval['silhouette']:.3f}")

    # Cluster size statistics
    if n_clusters > 0:
        cluster_sizes = [np.sum(final_labels == i) for i in np.unique(final_labels) if i != -1]
        avg_size = np.mean(cluster_sizes)
        min_size = np.min(cluster_sizes)
        max_size = np.max(cluster_sizes)
        logger.info(f"Cluster size: Best min={min_size}, Best max={max_size}, Average={avg_size:.1f}")

    logger.info("Analysis complete!")

    logger.info("Extracting the three largest clusters...")
    extract_top_clusters_to_excel()

if __name__ == "__main__":
    main()










# -*- coding: utf-8 -*-
"""
Detailed structural feature analysis of clusters - standalone version
Purpose: comprehensive structural feature visualisation of the largest clusters
"""

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, DataStructs, rdMolDescriptors, Descriptors
from rdkit.Chem.Draw import SimilarityMaps
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import logging
import warnings

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = 'Times New Roman'
sns.set_style("whitegrid")


def get_combined_fingerprint(mol):
    """Build a robust combined molecular fingerprint"""
    if not mol:
        return None

    try:
        # Morgan fingerprint
        morgan = AllChem.GetMorganFingerprintAsBitVect(mol, radius=3, nBits=1024)
        return morgan
    except Exception as e:
        logger.warning(f"Fingerprint generation failed: {str(e)}")
        return None


def analyze_cluster32_detailed():
    """
    Perform a detailed structural feature analysis of the clusters
    and generate all requested visualisation files
    """
    # File path configuration
    cluster_file = str(RESULTS_DIR / "safe" / "safe1-2.xlsx")
    output_prefix = str(RESULTS_DIR / "safe" / "safe1-2_analysis-all")

    try:
        logger.info("=" * 60)
        logger.info("Starting the detailed cluster structural feature analysis")
        logger.info("=" * 60)

        # Read the clustering data
        df = pd.read_excel(cluster_file, engine='openpyxl')
        logger.info(f"The cluster contains {len(df)} molecules")

        if df.empty:
            logger.error("Clustering data is empty; analysis aborted")
            return

        # Show basic data information
        logger.info(f"Data columns: {', '.join(df.columns.tolist())}")
        logger.info(f"Number column range: {df['Number'].min()} - {df['Number'].max()}")

        # ===================== Molecule processing =====================
        logger.info("Processing molecular structures...")

        molecules = []
        valid_indices = []
        valid_numbers = []

        for idx, row in df.iterrows():
            try:
                smi = str(row['SMILES']).strip()
                if smi and smi != 'nan':
                    mol = Chem.MolFromSmiles(smi)
                    if mol:
                        molecules.append(mol)
                        valid_indices.append(idx)
                        valid_numbers.append(row['Number'])
                        logger.debug(f"Processed molecule {row['Number']}")
                    else:
                        logger.warning(f"Invalid SMILES: row {idx} - {smi}")
                else:
                    logger.warning(f"Empty SMILES: row {idx}")
            except Exception as e:
                logger.warning(f"Failed to process molecule {idx}: {str(e)}")

        if not molecules:
            logger.error("No valid molecules available for analysis")
            return

        logger.info(f"Successfully processed {len(molecules)} valid molecules")

        # ===================== 1. Structure visualisation =====================
        logger.info("Generating the molecular structure grid...")
        generate_structure_grid(molecules, valid_numbers, output_prefix)

        # ===================== 2. Descriptor analysis =====================
        logger.info("Analysing molecular descriptors...")
        descriptor_results = analyze_molecular_descriptors(molecules, valid_numbers, output_prefix)

        # ===================== 3. Substructure analysis =====================
        logger.info("Analysing substructures...")
        functional_group_results = analyze_functional_groups(molecules, output_prefix)

        # ===================== 4. Similarity analysis =====================
        logger.info("Analysing similarity...")
        similarity_results = analyze_similarity(molecules, output_prefix)

        # ===================== 5. Generate the comprehensive report =====================
        logger.info("Generating the comprehensive analysis report...")
        generate_comprehensive_report(molecules, descriptor_results, functional_group_results,
                                      similarity_results, output_prefix, len(df))

        logger.info("=" * 60)
        logger.info("Cluster analysis complete!")
        logger.info(f"All results saved under: {output_prefix}_*")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Cluster analysis failed: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())


def generate_structure_grid(molecules, numbers, output_prefix):
    """Generate the molecular structure grid figure"""
    try:
        n_mols = len(molecules)
        if n_mols == 0:
            return

        # Compute a suitable grid layout
        mols_per_row = min(5, n_mols)
        n_rows = (n_mols + mols_per_row - 1) // mols_per_row

        # Adjust the figure size
        fig_width = min(20, mols_per_row * 3)
        fig_height = max(6, n_rows * 3)

        fig = plt.figure(figsize=(fig_width, fig_height))

        # Prepare the labels
        legends = [f"Number: {num}" for num in numbers]

        # Draw the molecule grid
        img = Draw.MolsToGridImage(
            molecules,
            molsPerRow=mols_per_row,
            subImgSize=(300, 300),
            legends=legends,
            returnPNG=False
        )

        plt.imshow(img)
        plt.axis('off')
        plt.title(f'Cluster 32 Molecular Structures\nTotal: {n_mols} molecules',
                  fontsize=16, pad=20)
        plt.tight_layout()

        # Save the figure
        fig.savefig(f"{output_prefix}_structures-all.png", dpi=300, bbox_inches='tight')
        fig.savefig(f"{output_prefix}_structures-all.svg", bbox_inches='tight')
        plt.close(fig)
        logger.info("✓ Molecular structure grid saved")

    except Exception as e:
        logger.error(f"Failed to generate the structure grid: {str(e)}")


def analyze_molecular_descriptors(molecules, numbers, output_prefix):
    """Analyse molecular descriptors"""
    descriptors = []

    try:
        logger.info("Computing molecular descriptors...")

        for i, mol in enumerate(tqdm(molecules, desc="Computing descriptors")):
            try:
                desc = {}

                # Basic physicochemical descriptors
                desc['Molecular_Weight'] = Descriptors.MolWt(mol)
                desc['LogP'] = Descriptors.MolLogP(mol)
                desc['TPSA'] = Descriptors.TPSA(mol)
                desc['HBD'] = Descriptors.NumHDonors(mol)  # hydrogen-bond donors
                desc['HBA'] = Descriptors.NumHAcceptors(mol)  # hydrogen-bond acceptors
                desc['Rotatable_Bonds'] = Descriptors.NumRotatableBonds(mol)
                desc['Aromatic_Rings'] = Descriptors.NumAromaticRings(mol)
                desc['Heavy_Atoms'] = Descriptors.HeavyAtomCount(mol)

                # Ring systems
                desc['Rings'] = Descriptors.RingCount(mol)

                # Other important descriptors
                desc['Fraction_Csp3'] = Descriptors.FractionCsp3(mol)
                desc['Num_RotatableBonds'] = Descriptors.NumRotatableBonds(mol)
                desc['Num_AromaticRings'] = Descriptors.NumAromaticRings(mol)
                desc['Num_AliphaticRings'] = Descriptors.NumAliphaticRings(mol)

                descriptors.append(desc)

            except Exception as e:
                logger.warning(f"Descriptor computation failed for molecule {i}: {str(e)}")
                descriptors.append({})

        # Build the descriptor data frame
        desc_df = pd.DataFrame(descriptors)
        desc_df['Number'] = numbers

        # Reorder the columns
        col_order = ['Number'] + [col for col in desc_df.columns if col != 'Number']
        desc_df = desc_df[col_order]

        # Save the descriptor data
        desc_df.to_excel(f"{output_prefix}_descriptors.xlsx", index=False)
        logger.info("✓ Molecular descriptor data saved")

        # Generate the descriptor distribution figure
        generate_descriptor_distribution(desc_df, output_prefix)

        return desc_df

    except Exception as e:
        logger.error(f"Descriptor analysis failed: {str(e)}")
        return pd.DataFrame()


def generate_descriptor_distribution(desc_df, output_prefix):
    """Generate the descriptor distribution figure"""
    try:
        # Select numeric columns for plotting (excluding Number)
        numeric_cols = desc_df.select_dtypes(include=[np.number]).columns.tolist()
        if 'Number' in numeric_cols:
            numeric_cols.remove('Number')

        if not numeric_cols:
            logger.warning("No numeric descriptors available for plotting")
            return

        # Create the multi-panel layout
        n_plots = len(numeric_cols)
        n_cols = 3
        n_rows = (n_plots + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
        if n_plots == 1:
            axes = np.array([axes])
        if n_rows == 1:
            axes = axes.reshape(1, -1)

        axes_flat = axes.flatten()

        for i, col in enumerate(numeric_cols):
            if i < len(axes_flat):
                ax = axes_flat[i]

                # Draw the histogram
                data = desc_df[col].dropna()
                if len(data) > 0:
                    ax.hist(data, bins=min(20, len(data) // 2), alpha=0.7,
                            color='lightblue', edgecolor='black')
                    ax.set_title(f'Distribution of {col}', fontsize=12)
                    ax.set_xlabel(col)
                    ax.set_ylabel('Frequency')

                    # Add summary statistics
                    mean_val = data.mean()
                    std_val = data.std()
                    ax.axvline(mean_val, color='red', linestyle='--',
                               label=f'Mean: {mean_val:.2f}')
                    ax.axvline(mean_val + std_val, color='orange', linestyle=':', alpha=0.7)
                    ax.axvline(mean_val - std_val, color='orange', linestyle=':', alpha=0.7)
                    ax.legend(fontsize=8)

        # Hide the unused panels
        for j in range(i + 1, len(axes_flat)):
            axes_flat[j].axis('off')

        plt.suptitle('Molecular Descriptors Distribution', fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(f"{output_prefix}_descriptors_distribution-all.png", dpi=300, bbox_inches='tight')
        plt.savefig(f"{output_prefix}_descriptors_distribution-all.svg", bbox_inches='tight')
        plt.close()
        logger.info("✓ Descriptor distribution figure saved")

    except Exception as e:
        logger.error(f"Failed to generate the descriptor distribution figure: {str(e)}")


def analyze_functional_groups(molecules, output_prefix):
    """Analyse functional group distribution from a pesticide-development perspective"""
    try:
        # Pesticide-related functional group SMARTS patterns
        functional_groups = {
            # === Core active groups ===
            # Phosphorus-containing groups (organophosphorus pesticides)
            'Phosphate': 'P(=O)(O)(O)O',
            'Phosphorothioate': 'P(=O)(S)(O)',  # phosphorothioate
            'Phosphonate': 'P(=O)(O)C',
            'Phosphinate': 'P(=O)(C)C',
            'Phosphine_Oxide': 'P=O',

            # Nitrogen-containing groups
            'Primary_Amine': '[NX3;H2]',
            'Secondary_Amine': '[NX3;H1]',
            'Tertiary_Amine': '[NX3]',
            'Quaternary_Ammonium': '[N+4]',  # quaternary ammonium salts
            'Amide': 'C(=O)[NX3]',
            'Nitro': '[N+](=O)[O-]',  # nitro compounds
            'Nitroso': 'N=O',
            'Cyanate': 'N#C',
            'Isocyanate': 'N=C=O',
            'Azide': '[N-]=[N+]=[N]',
            'Imine': 'C=N',
            'Oxime': 'C=N-O',
            'Hydrazone': 'C=N-N',
            'Enamine': 'C=C-N',

            # Heterocyclic nitrogen (triazole, pyridine, pyrimidine, etc.)
            'Triazole': 'c1cnn1',  # triazole
            'Imidazole': 'c1cncn1',  # imidazole
            'Pyridine': 'n1ccccc1',  # pyridine
            'Pyrimidine': 'n1cncc1',  # pyrimidine
            'Pyrazole': 'c1cnnc1',  # pyrazole
            'Triazine': 'c1nc(N)nc(N)n1',  # triazine

            # === Halogen substitution (affects lipophilicity and stability) ===
            'Fluorine': '[F]',
            'Chlorine': '[Cl]',
            'Bromine': '[Br]',
            'Iodine': '[I]',
            'CF3_Group': 'FC(F)(F)',  # trifluoromethyl
            'OCF3_Group': 'OC(F)(F)F',  # trifluoromethoxy

            # === Sulfur-containing groups ===
            'Sulfonyl': 'S(=O)(=O)',
            'Sulfonate': 'S(=O)(=O)[OX2]',
            'Sulfonamide': 'S(=O)(=O)[NX3]',
            'Sulfoxide': '[S](=O)',
            'Sulfone': '[S](=O)(=O)',
            'Thioether': 'C-S-C',
            'Disulfide': 'SS',
            'Thiocyanate': 'S-C#N',
            'Isothiocyanate': 'N=C=S',

            # === Carboxylic acids and derivatives ===
            'Carboxylic_Acid': 'C(=O)[OH]',
            'Ester': 'C(=O)[OX2]',  # esters (pyrethroids)
            'Acid_Chloride': 'C(=O)Cl',
            'Anhydride': 'C(=O)OC(=O)',

            # === Other important functional groups ===
            'Alcohol': '[OX2H]',
            'Phenol': 'Oc1ccccc1',
            'Ether': '[OD2]([#6])[#6]',
            'Ketone': 'C(=O)C',
            'Aldehyde': 'C(=O)[H]',
            'Epoxide': 'C1OC1',  # epoxide
            'Cyano': 'C#N',  # cyano
            'Carbamate': 'N-C(=O)O',  # carbamate
            'Urea': 'N-C(=O)-N',  # urea
            'Thiocarbamate': 'N-C(=S)O',  # thiocarbamate
            'Thiourea': 'N-C(=S)-N',  # thiourea

            # === Aromatic systems ===
            'Benzene': 'c1ccccc1',
            'Naphthalene': 'c12ccccc1cccc2',
            'Biphenyl': 'c1ccccc1-c2ccccc2',
            'Phenyl': 'c1ccccc1[*]',  # phenyl

            # === Unsaturated bonds ===
            'Alkene': 'C=C',
            'Alkyne': 'C#C',
            'Diene': 'C=CC=C',

            # === Pesticide-specific structures ===
            'Chloropyridine': 'Clc1ncccc1',  # chloropyridine
            'Chloropyrimidine': 'Clc1nccnc1',  # chloropyrimidine
            'Chlorotriazine': 'Clc1nc(N)nc(N)n1',  # chlorotriazine
            'Pyrethroid_Backbone': 'CC(C)=CC1C(=O)OC1',  # pyrethroid backbone
            'Strobilurin_Backbone': 'CC=CC(=O)Oc1ccccc1',  # strobilurin backbone
        }

        # Count the occurrence frequency of each functional group
        fg_stats = {}
        total_molecules = len(molecules)

        logger.info("Analysing functional group distribution from a pesticide-development perspective...")

        # Show a progress bar
        for fg_name, smarts in tqdm(functional_groups.items(), desc="Pesticide functional group analysis"):
            try:
                pattern = Chem.MolFromSmarts(smarts)
                if pattern is None:
                    logger.warning(f"Invalid SMARTS pattern for functional group {fg_name}: {smarts}")
                    continue

                counts = []
                for mol in molecules:
                    if mol is None:
                        counts.append(0)
                        continue
                    try:
                        matches = mol.GetSubstructMatches(pattern)
                        counts.append(len(matches))
                    except:
                        counts.append(0)

                molecules_with_fg = sum(1 for c in counts if c > 0)
                if total_molecules > 0:
                    fg_stats[fg_name] = {
                        'total_occurrences': sum(counts),
                        'frequency': molecules_with_fg / total_molecules,
                        'molecules_with': molecules_with_fg,
                        'avg_per_molecule': sum(counts) / total_molecules,
                        'coverage_percentage': (molecules_with_fg / total_molecules) * 100
                    }

            except Exception as e:
                logger.warning(f"Functional group analysis failed for {fg_name}: {str(e)}")

        # Generate the pesticide-specific functional group visualisations
        generate_pesticide_functional_group_plots(fg_stats, total_molecules, output_prefix)

        # Generate the pesticide characterisation report
        generate_pesticide_characterization_report(fg_stats, total_molecules, output_prefix)

        return fg_stats

    except Exception as e:
        logger.error(f"Pesticide functional group analysis failed: {str(e)}")
        return {}


def generate_pesticide_functional_group_plots(fg_stats, total_molecules, output_prefix):
    """Generate the pesticide-specific functional group figures"""
    try:
        if not fg_stats:
            logger.warning("No functional group data available for visualization")
            return

        # Sort by frequency
        fg_names = list(fg_stats.keys())
        frequencies = [fg_stats[fg]['frequency'] for fg in fg_names]
        sorted_indices = np.argsort(frequencies)[::-1]
        sorted_fg_names = [fg_names[i] for i in sorted_indices]
        y_pos = np.arange(len(sorted_fg_names))

        # Show only the 30 most frequent groups to keep the chart readable
        display_limit = min(30, len(sorted_fg_names))
        display_fg_names = sorted_fg_names[:display_limit]
        display_y_pos = np.arange(display_limit)

        # 1. Functional group frequency chart
        plt.figure(figsize=(14, max(10, display_limit * 0.4)))
        display_frequencies = [fg_stats[fg]['frequency'] for fg in display_fg_names]
        bars = plt.barh(display_y_pos, display_frequencies,
                        color=['#FF6B6B' if 'Phosph' in fg else  # phosphorus-related - red
                               '#4ECDC4' if 'amine' in fg.lower() else  # amines - cyan
                               '#45B7D1' if 'azole' in fg.lower() else  # azoles - blue
                               '#96CEB4' if 'Halogen' in fg else  # halogens - green
                               '#FECA57' if 'Sulf' in fg else  # sulfur-related - yellow
                               '#FF9FF3' for fg in display_fg_names],  # others - pink
                        alpha=0.8)

        plt.yticks(display_y_pos, display_fg_names)
        plt.xlabel('Frequency', fontsize=12)
        plt.ylabel('Functional Groups', fontsize=12)
        plt.title('Pesticide Molecular Functional Group Distribution Analysis', fontsize=14, fontweight='bold')
        plt.xlim(0, 1)
        plt.gca().invert_yaxis()

        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            plt.text(width + 0.01, bar.get_y() + bar.get_height() / 2,
                     f'{width:.3f}', ha='left', va='center', fontsize=9)

        plt.tight_layout()
        plt.savefig(f"{output_prefix}_pesticide_functional_groups_frequency.png",
                    dpi=300, bbox_inches='tight')
        plt.close()

        # 2. Functional group analysis grouped by category
        category_stats = categorize_pesticide_functional_groups(fg_stats)
        plot_functional_group_categories(category_stats, output_prefix)

        # 3. Pesticide property radar chart
        plot_pesticide_property_radar(fg_stats, output_prefix)

        logger.info(f"✓ Pesticide functional group analysis completed, professional charts generated")

    except Exception as e:
        logger.error(f"Pesticide functional group visualization failed: {str(e)}")


def categorize_pesticide_functional_groups(fg_stats):
    """Group functional groups into pesticide-related categories"""
    categories = {
        'Phosphorus-containing group': ['Phosphate', 'Phosphorothioate', 'Phosphonate', 'Phosphinate', 'Phosphine_Oxide'],
        'Nitrogen-containing group': ['Primary_Amine', 'Secondary_Amine', 'Tertiary_Amine', 'Amide', 'Thiocarbamate', 'Nitro', 'Nitroso', 'Cyano', 'Cyanate', 'Imine','Urea','Carbamate','Thiourea'],
        'Azole': ['Triazole', 'Imidazole', 'Pyridine', 'Pyrimidine', 'Pyrazole', 'Triazine'],
        'halogen substitution': ['Fluorine', 'Chlorine', 'Bromine', 'Iodine', 'CF3_Group', 'OCF3_Group'],
        'Sulfur-containing group': ['Sulfonyl', 'Sulfonate', 'Sulfonamide', 'Sulfoxide', 'Sulfone', 'Thioether'],
        'ester/acid': ['Carboxylic_Acid', 'Ester', 'Carbamate', 'Urea', 'Thiocarbamate', 'Thiourea'],
        'Other groups': ['Phenol', 'Ether', 'Ketone', 'Aldehyde']
    }

    category_results = {}
    for category, groups in categories.items():
        total_frequency = 0
        total_molecules_with = 0
        count = 0

        for fg in groups:
            if fg in fg_stats:
                total_frequency += fg_stats[fg]['frequency']
                total_molecules_with += fg_stats[fg]['molecules_with']
                count += 1

        if count > 0:
            category_results[category] = {
                'avg_frequency': total_frequency / count,
                'total_molecules': total_molecules_with,
                'frequency': total_molecules_with / 1108,
                'group_count': count
            }

    return category_results


def plot_functional_group_categories(category_stats, output_prefix):
    """Draw the functional group category figure"""

    if not category_stats:
        return

    categories = list(category_stats.keys())
    frequencies = [category_stats[cat]['frequency'] for cat in categories]

    plt.figure(figsize=(10, 8))
    bars = plt.bar(categories, frequencies, color='lightsteelblue', alpha=0.8)
    plt.ylabel('frequency', fontsize=12)
    plt.xlabel('Functional Group Categories', fontsize=12)
    plt.title('Functional Group Category Distribution', fontsize=14, pad=10, y=-0.15)

    # Set the y-axis range to 0-1
    plt.ylim(2.0, 0)

    # Get the current axes
    ax = plt.gca()

    # Move the x-axis to the top
    ax.xaxis.set_ticks_position('top')  # place the ticks on top
    ax.xaxis.set_label_position('top')  # place the label on top

    # Hide the bottom spine
    ax.spines['bottom'].set_visible(False)

    # Optionally make the top spine more prominent
    ax.spines['top'].set_linewidth(1.2)

    # Rotate the x-axis labels (now shown on top)
    plt.xticks(rotation=45, ha='left', fontsize=10)  # left-align the labels for readability

    # Adjust the y-axis label position
    ax.yaxis.set_label_coords(-0.08, 0.5)

    # Add value labels on top of bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 0.02,
                 f'{height:.2f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(f"{output_prefix}_pesticide_functional_categories2.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_prefix}_pesticide_functional_categories2.svg", bbox_inches='tight')
    plt.close()


def plot_pesticide_property_radar(fg_stats, output_prefix):
    """Draw the property radar chart"""
    # Define the relevant property indicators
    properties = {
        'Bioactivity': ['Phosphate', 'Phosphorothioate', 'Carbamate', 'Urea', 'Triazole', 'Imidazole'],
        'Systemicity': ['Amide', 'Amine', 'Alcohol', 'Carboxylic_Acid'],
        'Stability': ['Halogen', 'CF3_Group', 'Aromatic', 'Nitro'],
        'Selectivity': ['Ester', 'Ether', 'Sulfonyl', 'Sulfonamide'],
        'Environmental_Safety': ['Ester', 'Amide', 'Alcohol', 'Phenol'],
        'Lipophilicity': ['Halogen', 'CF3_Group', 'Aromatic', 'Alkyl']
    }

    # Compute the score for each property
    scores = []
    labels = list(properties.keys())

    for prop, groups in properties.items():
        score = 0
        for fg in groups:
            # Fuzzy-match the functional group names
            matching_fgs = [k for k in fg_stats.keys() if any(g in k for g in groups if g in k)]
            for match_fg in matching_fgs:
                score += fg_stats[match_fg]['frequency']
        scores.append(min(score, 1.0))  # cap at 1

    # Draw the radar chart
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    scores += scores[:1]  # close the radar polygon
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
    ax.fill(angles, scores, color='red', alpha=0.25)
    ax.plot(angles, scores, color='red', linewidth=2)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_title('Pesticide Molecular Property Radar Chart', size=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f"{output_prefix}_pesticide_property_radar.png",
                dpi=300, bbox_inches='tight')
    plt.close()


def generate_pesticide_characterization_report(fg_stats, total_molecules, output_prefix):
    """Generate the pesticide characterisation report"""
    try:
        # Save the detailed statistics
        fg_df = pd.DataFrame([
            {
                'Functional_Group': fg,
                'Frequency': stats['frequency'],
                'Molecules_With': stats['molecules_with'],
                'Total_Occurrences': stats['total_occurrences'],
                'Average_per_Molecule': stats['avg_per_molecule'],
                'Coverage_Percentage': stats['coverage_percentage']
            }
            for fg, stats in fg_stats.items()
        ])

        fg_df = fg_df.sort_values('Frequency', ascending=False)
        fg_df.to_excel(f"{output_prefix}_pesticide_functional_groups.xlsx", index=False)
        fg_df.to_csv(f"{output_prefix}_pesticide_functional_groups.csv", index=False)

        # Generate a brief report
        with open(f"{output_prefix}_pesticide_analysis_report.txt", "w") as f:
            f.write("=== PESTICIDE MOLECULAR CHARACTERIZATION REPORT ===\n\n")
            f.write(f"Total Molecules Analyzed: {total_molecules}\n")
            f.write(f"Functional Groups Detected: {len(fg_stats)}\n\n")

            # Key functional group statistics
            f.write("\nKEY FUNCTIONAL GROUP STATISTICS:\n")
            important_groups = ['Phosphate', 'Carbamate', 'Triazole', 'Chlorine', 'CF3_Group']
            for group in important_groups:
                if group in fg_stats:
                    freq = fg_stats[group]['frequency']
                    f.write(f"{group}: {freq:.3f} ({fg_stats[group]['molecules_with']} molecules)\n")

            f.write("\n=== Analysis complete ===\n")

        logger.info(f"✓ Pesticide characterisation report generated")

    except Exception as e:
        logger.error(f"Failed to generate the pesticide analysis report: {str(e)}")


def analyze_similarity(molecules, output_prefix):
    """Analyse intra-cluster similarity"""
    try:
        n_mols = len(molecules)
        if n_mols <= 1:
            logger.warning("Too few molecules for similarity analysis")
            return {}

        logger.info("Computing the intra-cluster similarity matrix...")

        # Generate fingerprints
        fps = []
        valid_indices = []
        for i, mol in enumerate(tqdm(molecules, desc="Generating fingerprints")):
            fp = get_combined_fingerprint(mol)
            if fp:
                fps.append(fp)
                valid_indices.append(i)

        if len(fps) <= 1:
            logger.warning("Too few valid fingerprints to compute similarity")
            return {}

        # Compute the similarity matrix
        n_valid = len(fps)
        sim_matrix = np.zeros((n_valid, n_valid))

        logger.info("Computing similarities...")
        for i in tqdm(range(n_valid), desc="Computing similarities"):
            for j in range(i, n_valid):
                sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
                sim_matrix[i, j] = sim
                sim_matrix[j, i] = sim

        # Generate the similarity heat map
        generate_similarity_heatmap(sim_matrix, output_prefix, valid_indices)

        # Compute summary statistics
        np.fill_diagonal(sim_matrix, np.nan)  # ignore the diagonal
        similarity_stats = {
            'avg_similarity': np.nanmean(sim_matrix),
            'min_similarity': np.nanmin(sim_matrix),
            'max_similarity': np.nanmax(sim_matrix),
            'std_similarity': np.nanstd(sim_matrix)
        }

        logger.info(f"Intra-cluster similarity statistics: mean={similarity_stats['avg_similarity']:.3f}, "
                    f"range=[{similarity_stats['min_similarity']:.3f}-{similarity_stats['max_similarity']:.3f}]")

        return similarity_stats

    except Exception as e:
        logger.error(f"Similarity analysis failed: {str(e)}")
        return {}


def generate_similarity_heatmap(sim_matrix, output_prefix, valid_indices):
    """Generate the similarity heat map"""
    try:
        fig, ax = plt.subplots(figsize=(10, 8))

        # Create the heat map
        im = ax.imshow(sim_matrix, cmap='viridis', aspect='auto',
                       vmin=0, vmax=1, interpolation='nearest')

        # Set the colour bar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Tanimoto Similarity', fontsize=12)

        # Configure the axes
        n_mols = len(sim_matrix)
        if n_mols <= 20:  # show labels only for small sets
            ax.set_xticks(range(n_mols))
            ax.set_yticks(range(n_mols))
            ax.set_xticklabels([f'M{i + 1}' for i in range(n_mols)], rotation=45, fontsize=8)
            ax.set_yticklabels([f'M{i + 1}' for i in range(n_mols)], fontsize=8)
        else:
            # For larger sets show one label every ten molecules
            xticks = range(0, n_mols, max(1, n_mols // 10))
            yticks = range(0, n_mols, max(1, n_mols // 10))
            ax.set_xticks(xticks)
            ax.set_yticks(yticks)
            ax.set_xticklabels([f'M{i + 1}' for i in xticks], rotation=45, fontsize=6)
            ax.set_yticklabels([f'M{i + 1}' for i in yticks], fontsize=6)

        ax.set_xlabel('Molecule Index')
        ax.set_ylabel('Molecule Index')
        ax.set_title(f'Intra-cluster Similarity Matrix - Cluster 32\n({n_mols} molecules)')

        # Add a grid
        ax.set_xticks(np.arange(-0.5, n_mols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_mols, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle='-', linewidth=0.5)
        ax.tick_params(which="minor", bottom=False, left=False)

        plt.tight_layout()
        plt.savefig(f"{output_prefix}_similarity_heatmap-all.png", dpi=300, bbox_inches='tight')
        plt.savefig(f"{output_prefix}_similarity_heatmap-all.svg", bbox_inches='tight')
        plt.close()

        # Save the similarity matrix data
        sim_df = pd.DataFrame(sim_matrix)
        sim_df.columns = [f"Mol_{i + 1}" for i in range(len(sim_matrix))]
        sim_df.index = [f"Mol_{i + 1}" for i in range(len(sim_matrix))]
        sim_df.to_excel(f"{output_prefix}_similarity_matrix.xlsx")

        logger.info("✓ Similarity analysis complete")

    except Exception as e:
        logger.error(f"Failed to generate the similarity heat map: {str(e)}")


def generate_comprehensive_report(molecules, descriptor_results, functional_group_results,
                                  similarity_results, output_prefix, original_count):
    """Generate the comprehensive analysis report"""
    try:
        report_lines = [
            "=" * 70,
            "CLUSTER 32 COMPREHENSIVE STRUCTURAL ANALYSIS REPORT",
            "=" * 70,
            f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Original molecules in cluster: {original_count}",
            f"Valid molecules processed: {len(molecules)}",
            f"Success rate: {len(molecules) / original_count * 100:.1f}%",
            "",
            "EXECUTIVE SUMMARY:",
            "-" * 50
        ]

        # Basic information
        if molecules:
            report_lines.append(f"• Cluster contains {len(molecules)} successfully processed molecules")

        # Descriptor summary
        if not descriptor_results.empty:
            numeric_cols = descriptor_results.select_dtypes(include=[np.number]).columns.tolist()
            if 'Number' in numeric_cols:
                numeric_cols.remove('Number')

            if numeric_cols:
                report_lines.append("\nMOLECULAR DESCRIPTORS SUMMARY:")
                report_lines.append("-" * 40)

                for col in numeric_cols[:10]:  # show the first 10 descriptors
                    if col in descriptor_results.columns:
                        stats = descriptor_results[col].describe()
                        report_lines.append(f"{col}:")
                        report_lines.append(f"  Mean: {stats['mean']:.2f} ± {stats['std']:.2f}")
                        report_lines.append(f"  Range: {stats['min']:.2f} - {stats['max']:.2f}")

        # Functional group summary
        if functional_group_results:
            report_lines.append("\nTOP FUNCTIONAL GROUPS:")
            report_lines.append("-" * 40)

            # Sort by frequency
            sorted_fg = sorted(functional_group_results.items(),
                               key=lambda x: x[1]['frequency'], reverse=True)

            for fg_name, stats in sorted_fg[:10]:  # show the first 10
                report_lines.append(f"{fg_name}: {stats['frequency']:.1%} "
                                    f"({stats['molecules_with']}/{len(molecules)} molecules)")

        # Similarity summary
        if similarity_results:
            report_lines.append("\nSIMILARITY ANALYSIS:")
            report_lines.append("-" * 40)
            report_lines.append(f"Average intra-cluster similarity: {similarity_results['avg_similarity']:.3f}")
            report_lines.append(f"Similarity range: {similarity_results['min_similarity']:.3f} - "
                                f"{similarity_results['max_similarity']:.3f}")
            report_lines.append(f"Similarity standard deviation: {similarity_results['std_similarity']:.3f}")

        # Structural diversity analysis
        if len(molecules) > 1:
            report_lines.append("\nSTRUCTURAL DIVERSITY:")
            report_lines.append("-" * 40)

            # Compute a few simple diversity indicators
            heavy_atoms = [mol.GetNumHeavyAtoms() for mol in molecules]
            ring_counts = [Descriptors.RingCount(mol) for mol in molecules]

            report_lines.append(f"Heavy atoms range: {min(heavy_atoms)} - {max(heavy_atoms)}")
            report_lines.append(f"Ring counts range: {min(ring_counts)} - {max(ring_counts)}")

        report_lines.extend([
            "",
            "GENERATED FILES:",
            "-" * 50,
            f"1. Structure visualization: {output_prefix}_structures.{{png,svg}}",
            f"2. Descriptor analysis: {output_prefix}_descriptors.xlsx",
            f"3. Descriptor distribution: {output_prefix}_descriptors_distribution.{{png,svg}}",
            f"4. Functional group analysis: {output_prefix}_functional_groups.xlsx",
            f"5. Functional group visualization: {output_prefix}_functional_groups.{{png,svg}}",
            f"6. Similarity matrix: {output_prefix}_similarity_matrix.xlsx",
            f"7. Similarity heatmap: {output_prefix}_similarity_heatmap.{{png,svg}}",
            f"8. This report: {output_prefix}_analysis_report.txt",
            "",
            "=" * 70,
            "ANALYSIS COMPLETE",
            "=" * 70
        ])

        # Save the report
        report_text = "\n".join(report_lines)
        with open(f"{output_prefix}_analysis_report.txt", 'w', encoding='utf-8') as f:
            f.write(report_text)

        # Show a summary in the log
        logger.info("\n" + "\n".join(report_lines[:20]))  # show only the first 20 lines

        logger.info("✓ Comprehensive analysis report generated")

    except Exception as e:
        logger.error(f"Failed to generate the report: {str(e)}")


if __name__ == "__main__":
    analyze_cluster32_detailed()





