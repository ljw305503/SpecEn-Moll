"""SAR analysis over the full compound set.

Part 1 - Spearman correlation screening between the normalised descriptors of
         ``results/SAR/combing/all compounds analysis3.csv`` and the activity label.
Part 2 - Combined-fingerprint clustering (DBSCAN vs. average-linkage hierarchical,
         cluster number chosen by silhouette) with a UMAP projection and a
         structure grid per cluster.

Inputs
------
results/SAR/combing/all compounds analysis3.csv   (Number, smiles, label, descriptors)
dataset/all compounds analysis.xlsx              (canonical table, used by Part 2)

Outputs (results/SAR/combing/)
------------------------------
spearman_correlation_with_pvalue.{png,svg}
raincloud_plots1.{png,svg}
all compounds analysis_optimized1.xlsx
umap_clustering1.{png,svg}
clustering_analysis1.{png,svg}
dendrogram1.{png,svg}          (hierarchical solution only)
cluster_structures1.{png,svg}
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.decomposition import PCA
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, DataStructs, rdMolDescriptors
from joblib import Parallel, delayed
from tqdm import tqdm
import umap
from matplotlib.patches import Ellipse

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "dataset"
RESULTS_DIR = REPO_ROOT / "results"
OUT_DIR = RESULTS_DIR / "SAR" / "combing"
INPUT_CSV = OUT_DIR / "all compounds analysis3.csv"

plt.rcParams["font.family"] = "Times New Roman"


# --------------------------------------------------------------------------- #
# Part 1: Spearman correlation screening
# --------------------------------------------------------------------------- #
def spearman_analysis():
    df = pd.read_csv(INPUT_CSV, encoding="utf-8")
    target_col = "label"

    numeric_cols = df.select_dtypes(include=["number"]).columns
    exclude_cols = ["label", "Number"]
    binary_cols = [c for c in numeric_cols
                   if set(df[c].dropna().unique()).issubset({0, 1})]
    normalize_cols = [c for c in numeric_cols if c not in exclude_cols + binary_cols]

    scaler = MinMaxScaler()
    df[normalize_cols] = scaler.fit_transform(df[normalize_cols])
    print(df.head())

    correlations = {}
    for col in numeric_cols:
        if col != target_col:
            corr, p_value = spearmanr(df[col], df[target_col])
            correlations[col] = (corr, p_value)
    corr_df = pd.DataFrame.from_dict(
        correlations, orient="index", columns=["Spearman Corr", "p-value"]
    ).sort_values(by="Spearman Corr", ascending=False)

    top_n = 20
    corr_df_top = corr_df.drop(index=["Activity Classification 2", "10mg"], errors="ignore").head(top_n)

    fig, ax1 = plt.subplots(figsize=(12, 8))
    colors = sns.color_palette("Spectral", len(corr_df_top))
    ax1.barh(corr_df_top.index, corr_df_top["Spearman Corr"], color=colors, alpha=0.7)
    ax1.set_xlabel("Spearman Correlation", fontsize=14)
    ax1.set_ylabel("Features", fontsize=14)
    ax1.set_title(f"Top {top_n} Spearman Correlations with label", fontsize=16)
    ax1.invert_yaxis()

    for i, v in enumerate(corr_df_top["Spearman Corr"]):
        ax1.text(v, i, f"{v:.2f}", ha="left", va="center", fontsize=12)

    ax2 = ax1.twiny()
    ax2.scatter(corr_df_top["p-value"], corr_df_top.index, color="black",
                label="p-value", marker="o", s=50)
    ax2.set_xlabel("p-value (log scale)", fontsize=14)
    ax2.set_xscale("log")
    ax2.legend(loc="lower right")

    plt.savefig(OUT_DIR / "spearman_correlation_with_pvalue.png", dpi=800, bbox_inches="tight")
    plt.savefig(OUT_DIR / "spearman_correlation_with_pvalue.svg")
    plt.close(fig)

    top_positive_features = corr_df[corr_df["Spearman Corr"] > 0].index[:5]
    if len(top_positive_features) == 0:
        print("no positively correlated features, nothing to plot")
        return

    fig = plt.figure(figsize=(15, 6))
    for i, feature in enumerate(top_positive_features):
        plt.subplot(1, len(top_positive_features), i + 1)
        temp_df = df[[feature, "label"]].melt(id_vars="label", value_vars=feature)
        temp_df.rename(columns={"value": feature}, inplace=True)
        sns.violinplot(data=temp_df, x="label", y=feature, hue="label", split=True, inner=None,
                       palette={0: "#7DF9FF", 1: "#F8C8DC"})
        sns.swarmplot(data=temp_df, x="label", y=feature, hue="label", dodge=True, size=3,
                      palette={0: "blue", 1: "red"})
        sns.boxplot(data=temp_df, x="label", y=feature, hue="label", width=0.2, notch=True,
                    palette={0: "#7DF9FF", 1: "#F8C8DC"})
        plt.title(feature, fontsize=14)
        plt.xlabel("label", fontsize=12)
        plt.ylabel(feature, fontsize=12)
        plt.legend([], frameon=False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "raincloud_plots1.png", dpi=600, bbox_inches="tight")
    plt.savefig(OUT_DIR / "raincloud_plots1.svg", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Part 2: fingerprinted clustering
# --------------------------------------------------------------------------- #
def get_combined_fingerprint(mol):
    """Composite fingerprint matching SI Table S1.

    Morgan (radius 3, 1024 bits) + atom-pair (512 bits) + topological torsion
    (512 bits) + MACCS (166 keys) + feature-based Morgan (radius 2, 512 bits).
    """
    morgan = AllChem.GetMorganFingerprintAsBitVect(mol, radius=3, nBits=1024)
    atom_pair = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=512)
    topological = rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(mol, nBits=512)
    maccs = AllChem.GetMACCSKeysFingerprint(mol)
    feature_morgan = AllChem.GetMorganFingerprintAsBitVect(
        mol, radius=2, nBits=512, useFeatures=True
    )

    fingerprints = (morgan, atom_pair, topological, maccs, feature_morgan)
    total_bits = sum(fp.GetNumBits() for fp in fingerprints)
    combined = DataStructs.ExplicitBitVect(total_bits)
    offset = 0
    for fp in fingerprints:
        for bit in fp.GetOnBits():
            combined.SetBit(bit + offset)
        offset += fp.GetNumBits()
    return combined


def calculate_similarity(i, j, fps):
    return DataStructs.TanimotoSimilarity(fps[i], fps[j])


def clustering_analysis():
    input_file = DATASET_DIR / "all compounds analysis.xlsx"
    output_file = OUT_DIR / "all compounds analysis_optimized1.xlsx"
    dbscan_params = {"eps": 0.6, "min_samples": 3}

    # ---------------- data preparation ----------------
    print("Preprocessing data...")
    df = pd.read_excel(input_file, engine="openpyxl")
    smiles_list = df["smiles"].fillna("").tolist()
    number_list = df["Number"].tolist()
    label_list = df["label"].tolist()

    seen = set()
    valid_mols, valid_indices = [], []
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol:
            smi_hash = Chem.MolToSmiles(mol, isomericSmiles=True)
            if smi_hash not in seen:
                seen.add(smi_hash)
                AllChem.Compute2DCoords(mol)
                valid_mols.append(mol)
                valid_indices.append(idx)
        else:
            print(f"invalid SMILES: row {idx + 1} - {smi}")
    valid_labels = np.array(label_list)[valid_indices]

    # ---------------- features and similarity ----------------
    print("Building combined fingerprints...")
    fps = [get_combined_fingerprint(mol) for mol in tqdm(valid_mols, desc="fingerprints")]

    print("Computing similarity matrix...")
    n = len(fps)
    sim_matrix = np.eye(n)
    results = Parallel(n_jobs=-1)(
        delayed(calculate_similarity)(i, j, fps)
        for i in range(n) for j in range(i + 1, n)
    )
    triu = np.triu_indices(n, 1)
    sim_matrix[triu[0], triu[1]] = results
    sim_matrix = np.maximum(sim_matrix, sim_matrix.T)
    distance_matrix = 1 - sim_matrix

    # ---------------- clustering ----------------
    print("\nRunning clustering...")
    db = DBSCAN(eps=dbscan_params["eps"], min_samples=dbscan_params["min_samples"],
                metric="precomputed")
    db_labels = db.fit_predict(distance_matrix)

    silhouette_scores, calinski_scores = [], []
    possible_k = range(2, min(15, len(valid_mols) - 1))
    fp_matrix = np.array([np.array(fp) for fp in fps])

    for k in tqdm(possible_k, desc="candidate cluster counts"):
        model = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average")
        labels = model.fit_predict(distance_matrix)
        if len(set(labels)) < 2:
            silhouette_scores.append(-1)
            calinski_scores.append(-1)
            continue
        reduced = PCA(n_components=10).fit_transform(fp_matrix)
        silhouette_scores.append(silhouette_score(distance_matrix, labels, metric="precomputed"))
        calinski_scores.append(calinski_harabasz_score(reduced, labels))

    best_k = possible_k[np.argmax(silhouette_scores)]
    print(f"Automatically selected cluster count: {best_k}")

    agg = AgglomerativeClustering(n_clusters=best_k, metric="precomputed", linkage="average")
    agg_labels = agg.fit_predict(distance_matrix)

    def evaluate_clustering(labels):
        if len(set(labels)) < 2:
            return {"silhouette": -1, "calinski": -1}
        if -1 in labels:
            valid = np.array(labels) != -1
            filtered_labels = labels[valid]
            filtered_features = fp_matrix[valid]
        else:
            filtered_labels = labels
            filtered_features = fp_matrix
        reduced = PCA(n_components=min(15, filtered_features.shape[0], filtered_features.shape[1])
                      ).fit_transform(filtered_features)
        return {
            "silhouette": silhouette_score(distance_matrix, labels, metric="precomputed"),
            "calinski": calinski_harabasz_score(reduced, filtered_labels),
        }

    db_eval = evaluate_clustering(db_labels)
    agg_eval = evaluate_clustering(agg_labels)
    if db_eval["silhouette"] > agg_eval["silhouette"]:
        best_labels, best_method = db_labels, "DBSCAN"
    else:
        best_labels, best_method = agg_labels, "Hierarchical"

    df["Cluster"] = -1
    for idx, lab in zip(valid_indices, best_labels):
        df.at[idx, "Cluster"] = lab
    df.to_excel(output_file, index=False)

    # ---------------- visualisation ----------------
    print("Rendering figures...")
    fig = plt.figure(figsize=(15, 8))
    colors = np.array([plt.cm.Blues(0.6) if lbl == 0 else plt.cm.Reds(0.6)
                       for lbl in valid_labels])
    reducer = umap.UMAP(n_components=2, random_state=50, n_neighbors=100,
                        min_dist=0.01, metric="manhattan")
    projections = reducer.fit_transform(fp_matrix)

    ax = plt.subplot(111)
    ax.scatter(projections[:, 0], projections[:, 1], c=colors, alpha=0.7,
               edgecolors="w", s=50)

    unique_clusters = np.unique(best_labels)
    cluster_colors = plt.cm.nipy_spectral(np.linspace(0, 1, len(unique_clusters)))
    legend_elements = []
    for i, cluster in enumerate(unique_clusters):
        if cluster == -1:
            continue
        points = projections[np.where(best_labels == cluster)[0]]
        mean = np.mean(points, axis=0)
        eig_vals, eig_vecs = np.linalg.eigh(np.cov(points, rowvar=False))
        order = eig_vals.argsort()[::-1]
        eig_vals, eig_vecs = eig_vals[order], eig_vecs[:, order]
        angle = np.degrees(np.arctan2(eig_vecs[1, 0], eig_vecs[0, 0]))
        width, height = 2.4 * np.sqrt(eig_vals) * 2.0
        ax.add_patch(Ellipse(mean, width=width, height=height, angle=angle,
                             edgecolor=cluster_colors[i], facecolor="none", lw=2, alpha=0.8))
        legend_elements.append(plt.Line2D([0], [0], marker="o", color="w",
                                          label=f"Cluster {cluster}", markerfacecolor="white",
                                          markersize=12, markeredgecolor=cluster_colors[i],
                                          markeredgewidth=1))

    legend_elements.append(plt.Line2D([0], [0], marker="o", color="w", label="Label 0",
                                      markerfacecolor=plt.cm.Blues(0.6), markersize=10))
    legend_elements.append(plt.Line2D([0], [0], marker="o", color="w", label="Label 1",
                                      markerfacecolor=plt.cm.Reds(0.6), markersize=10))
    ax.legend(handles=legend_elements, loc="upper left", bbox_to_anchor=(1, 1))
    plt.title(f"{best_method} Clustering (UMAP Visualization)")
    plt.xlabel("UMAP Component 1")
    plt.ylabel("UMAP Component 2")
    plt.savefig(OUT_DIR / "umap_clustering1.png", dpi=300, bbox_inches="tight")
    plt.savefig(OUT_DIR / "umap_clustering1.svg")
    plt.close(fig)

    fig = plt.figure(figsize=(15, 8))
    plt.plot(possible_k, silhouette_scores, "b-o", label="Silhouette")
    plt.plot(possible_k, np.array(calinski_scores) / max(calinski_scores),
             "r--^", label="Calinski (scaled)")
    plt.axvline(x=best_k, color="k", linestyle="--")
    plt.title("Cluster Number Optimization")
    plt.xlabel("Number of clusters")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "clustering_analysis1.png")
    plt.savefig(OUT_DIR / "clustering_analysis1.svg")
    plt.close(fig)

    if best_method == "Hierarchical":
        fig = plt.figure(figsize=(15, 10))
        cluster_numbers = [number_list[idx] for idx in valid_indices]
        linked = linkage(distance_matrix, method="average")
        dendrogram(linked, orientation="top", labels=cluster_numbers, leaf_rotation=90)
        plt.xlabel("Compound Number")
        plt.ylabel("Distance")
        plt.title(f"Hierarchical Cluster Dendrogram (Silhouette={agg_eval['silhouette']:.2f})")
        plt.savefig(OUT_DIR / "dendrogram1.png")
        plt.savefig(OUT_DIR / "dendrogram1.svg")
        plt.close(fig)

    valid_clusters = [c for c in np.unique(best_labels) if c != -1]
    if valid_clusters:
        fig, axes = plt.subplots(len(valid_clusters), 1, figsize=(50, 20 * len(valid_clusters)))
        if len(valid_clusters) == 1:
            axes = [axes]
        for ax_idx, cluster_id in enumerate(valid_clusters):
            members = np.where(best_labels == cluster_id)[0]
            member_numbers = [str(number_list[valid_indices[m]]) for m in members[:20]]
            mols = [valid_mols[m] for m in members[:20]]
            if not mols:
                continue
            intra = distance_matrix[np.ix_(members, members)]
            np.fill_diagonal(intra, np.nan)
            stats = {
                "count": len(members),
                "avg_sim": 1 - np.nanmean(intra),
                "min_sim": 1 - np.nanmax(intra),
                "max_sim": 1 - np.nanmin(intra),
            }
            img = Draw.MolsToGridImage(mols, molsPerRow=10, subImgSize=(800, 800),
                                       legends=member_numbers)
            axes[ax_idx].imshow(img)
            axes[ax_idx].axis("off")
            axes[ax_idx].set_title(
                f"Cluster {cluster_id} | n molecules: {stats['count']} | "
                f"mean similarity: {stats['avg_sim']:.2f} | "
                f"range: {stats['min_sim']:.2f}-{stats['max_sim']:.2f}"
            )
        plt.tight_layout()
        plt.savefig(OUT_DIR / "cluster_structures1.png")
        plt.savefig(OUT_DIR / "cluster_structures1.svg")
        plt.close(fig)

    if best_method == "DBSCAN":
        n_clusters_db = len(np.unique(best_labels)) - (1 if -1 in best_labels else 0)
        noise_points = list(best_labels).count(-1)
    else:
        n_clusters_db = best_k
        noise_points = 0

    print("\n===== Clustering report =====")
    print(f"Valid molecules: {len(valid_mols)}")
    print(f"Best method: {best_method}")
    print(f"Silhouette score: {max(db_eval['silhouette'], agg_eval['silhouette']):.3f}")
    print(f"Calinski-Harabasz index: {max(db_eval['calinski'], agg_eval['calinski']):.1f}")
    if best_method == "DBSCAN":
        print(f"Clusters found: {n_clusters_db} (including {noise_points} noise points)")
    else:
        print(f"Chosen cluster count: {best_k}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spearman_analysis()
    clustering_analysis()


if __name__ == "__main__":
    main()
