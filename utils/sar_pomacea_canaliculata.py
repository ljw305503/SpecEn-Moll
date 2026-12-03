
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "dataset"
RESULTS_DIR = REPO_ROOT / "results"
# # Read the compound table, convert it and save as a numeric-format CSV
# import pandas as pd
# # Read the Excel file and remove empty strings
# file_path1 = "dataset/Pomacea canaliculata compounds analysis data.xlsx"
# data1 = pd.read_excel(file_path1).replace("", pd.NA)
# # # Check the data types
# # print("Original data types:")
# print(data1.dtypes)
# # Save as CSV
# csv_path1 = "results/SAR/Pomacea canaliculata/Pomacea canaliculata compounds analysis data.csv"
# data1.to_csv(csv_path1, index=False)
# print("Data has been successfully saved as a CSV file")


# # Validate and separate SMILES (check whether the compound SMILES are valid; print "All smiles are valid" when all are valid; save the valid and invalid SMILES datasets)
# import pandas as pd
# from rdkit import Chem
# df1 = pd.read_csv("results/SAR/Pomacea canaliculata/Pomacea canaliculata compounds analysis data.csv")
# # Check SMILES validity
# valid_smiles = []
# invalid_smiles = []
# def validate_smiles(smiles):
#     try:
#         mol = Chem.MolFromSmiles(smiles)
#         if mol is None:
#             invalid_smiles.append(smiles)
#         return mol
#     except Exception as e:
#         invalid_smiles.append(smiles)
#         return None
# # Apply the function to check SMILES
# df1['Mol'] = df1['smiles'].apply(validate_smiles)
# # Print the invalid SMILES strings
# if invalid_smiles:
#     print("Invalid smiles found:")
#     for smi in invalid_smiles:
#         print(smi)
# else:
#   print("All smiles are valid.")
# for index, row in df1.iterrows():
#     mol = Chem.MolFromSmiles(row['smiles'])
#     if mol is not None:
#         valid_smiles.append(row)
#     else:
#         invalid_smiles.append(row)
# # Save the valid SMILES data
# pd.DataFrame(valid_smiles).to_csv("results/SAR/Pomacea canaliculata/Pomacea canaliculata compounds analysis data1.csv", index=False)




# import pandas as pd
# from rdkit import Chem
# from rdkit.Chem import Descriptors
# from rdkit.Chem import Lipinski

# # Read the raw data
# df = pd.read_csv('results/SAR/Pomacea canaliculata/Pomacea canaliculata compounds analysis data1.csv')

# # Initialize the computed columns
# df['MW'] = None
# df['logP'] = None
# df['logD'] = None
# df['HBA'] = None
# df['HBD'] = None

# # Define the logD calculation function (default pH=7.4)
# def calculate_logd(smiles, pH=7.4):
#     try:
#         mol = Chem.MolFromSmiles(smiles)
#         return Descriptors.MolLogD(mol, pH)
#     except:
#         return None

# # Iterate and compute each property
# error_count = 0
# for idx, smiles in enumerate(df['smiles']):
#     try:
#         mol = Chem.MolFromSmiles(smiles)
        
#         # Molecular weight
#         df.at[idx, 'MW'] = Descriptors.MolWt(mol)
        
#         # logP
#         df.at[idx, 'logP'] = Descriptors.MolLogP(mol)
        
#         # logD (pH=7.4)
#         df.at[idx, 'logD'] = calculate_logd(smiles)
        
#         # Hydrogen bond acceptors and donors
#         df.at[idx, 'HBA'] = Lipinski.NumHAcceptors(mol)
#         df.at[idx, 'HBD'] = Lipinski.NumHDonors(mol)
        
#     except Exception as e:
#         error_count += 1
#         print(f"Error processing SMILES {idx}: {str(e)}")

# print(f"Successfully processed {len(df)-error_count} records, {error_count} records failed")

# # Save the results
# output_path = 'results/SAR/Pomacea canaliculata/Pomacea canaliculata compounds analysis data1-1.csv'
# df.to_csv(output_path, index=False)
# print(f"Results saved to: {output_path}")





# import pandas as pd
# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D
# from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# # Set the global font to Times New Roman
# plt.rcParams['font.family'] = 'Times New Roman'

# # Read the CSV file
# data = pd.read_csv('results/SAR/Pomacea canaliculata/Pomacea canaliculata compounds analysis data1-1.csv')

# # Get the required data
# x = data['HBA']
# y = data['MW']
# z = data['logP']

# # Get the minimum and maximum of the 3 descriptors
# x_min, x_max = min(x), max(x)
# y_min, y_max = min(y), 1760
# z_min, z_max = min(z), max(z)

# # Create the 3D figure
# fig = plt.figure(figsize=(12, 10))
# ax = fig.add_subplot(111, projection='3d')
# ax.view_init(elev=35, azim=20)

# # Plot the points corresponding to the compound molecules
# ax.scatter(x, y, z, c='purple', marker='o', label='Compound Molecules')

# # Define the 8 vertices of the box
# vertices = [
#     [x_min, y_min, z_min],
#     [x_max, y_min, z_min],
#     [x_max, y_max, z_min],
#     [x_min, y_max, z_min],
#     [x_min, y_min, z_max],
#     [x_max, y_min, z_max],
#     [x_max, y_max, z_max],
#     [x_min, y_max, z_max]
# ]

# # Define the 6 faces of the box
# faces = [
#     [vertices[0], vertices[1], vertices[2], vertices[3]],
#     [vertices[4], vertices[5], vertices[6], vertices[7]],
#     [vertices[0], vertices[1], vertices[5], vertices[4]],
#     [vertices[2], vertices[3], vertices[7], vertices[6]],
#     [vertices[0], vertices[3], vertices[7], vertices[4]],
#     [vertices[1], vertices[2], vertices[6], vertices[5]]
# ]

# # Create the Poly3DCollection object and add it to the 3D figure
# poly3d = Poly3DCollection(faces, alpha=0.2, facecolors='lightskyblue')
# ax.add_collection3d(poly3d)

# # Set the axis labels and title
# ax.set_xlabel('HBA',labelpad=20, fontsize=14, weight='bold')
# ax.set_ylabel('MW', labelpad=20, fontsize=14, weight='bold')
# ax.set_zlabel('logP', labelpad=10, fontsize=14, weight='bold')
# ax.set_title('3D Visualization of Compounds', fontsize=14, weight='bold')
# ax.tick_params(axis='x', labelsize=12)
# ax.tick_params(axis='y', labelsize=12)
# ax.tick_params(axis='z', labelsize=12)
# ax.legend()

# # Fix the axis ranges
# ax.set_xlim(40, -5)
# ax.set_ylim(0, 2000)
# ax.set_zlim(-5, 30)

# # Set the background of each 3D axis pane to white
# ax.w_xaxis.set_pane_color((1.0, 1.0, 1.0))  # X-axis pane
# ax.w_yaxis.set_pane_color((1.0, 1.0, 1.0))  # Y-axis pane
# ax.w_zaxis.set_pane_color((1.0, 1.0, 1.0))  # Z-axis pane

# # Show the figure
# plt.savefig('results/SAR/Pomacea canaliculata/Pc1-1.svg')
# plt.show()





# # Extract molecular descriptors and fingerprint features (using RDKit; derive the molecular formula, InChI and InChIKey from the compound SMILES, along with the corresponding 208 molecular descriptors and molecular fingerprints)
# import pandas as pd
# import numpy as np
# from rdkit import Chem
# from rdkit.Chem import Descriptors, AllChem, MACCSkeys, rdMolDescriptors
# from rdkit.Chem.rdMolDescriptors import CalcMolFormula
# from rdkit.Chem.inchi import MolToInchi, MolToInchiKey
# from rdkit import DataStructs

# # Load the data
# input_file1 = "results/SAR/Pomacea canaliculata/Pomacea canaliculata compounds analysis data1.csv"  # input compound table, must contain a SMILES column
# output_file1 = "results/SAR/Pomacea canaliculata/Pomacea canaliculata compounds analysis data2.csv"  # output file path

# # Read the table
# df1 = pd.read_csv(input_file1)

# # Ensure the data contains a 'smiles' column
# if 'smiles' not in df1.columns:
#     raise ValueError("The input table must contain a 'smiles' column!")

# # Prepare the DataFrame that stores all features
# descriptor_names = [desc[0] for desc in Descriptors._descList]
# columns = ['MolFormula', 'InChI', 'InChIKey'] + descriptor_names + [
#     'RDKFingerprint', 'TopologicalFP', 'MACCS',
#     'AtomPairsFP', 'TopologicalTorsionsFP',
#     'MorganFP_2', 'MorganFP_3', 'molprint2D'
# ]
# results = []

# # Iterate over SMILES to compute the features
# for idx, row in df1.iterrows():
#     smiles = row['smiles']
#     try:
#         # Convert SMILES into a molecule object
#         mol = Chem.MolFromSmiles(smiles)
#         if mol is None:
#             raise ValueError("Invalid SMILES")
#         Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL)
#         norm_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
#         # Get the molecular formula, InChI and InChIKey
#         mol_formula = CalcMolFormula(mol)
#         inchi = MolToInchi(mol)
#         inchi_key = MolToInchiKey(mol)

#         # Compute the 208 descriptors
#         descriptor_values = [Descriptors.__dict__[name](mol) for name in descriptor_names]

#         # Compute the fingerprint features
#         rdk_fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2).ToBitString()  # RDKFingerprint
#         topo_fp = AllChem.RDKFingerprint(mol).ToBitString()  # TopologicalFP
#         maccs_fp = MACCSkeys.GenMACCSKeys(mol).ToBitString()  # MACCS
#         atom_pairs_fp = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol).ToBitString()  # AtomPairsFP
#         topo_torsions_fp = rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(mol).ToBitString()  # TopologicalTorsionsFP
#         morgan_fp_2 = AllChem.GetMorganFingerprintAsBitVect(mol, 2).ToBitString()  # MorganFP_2
#         morgan_fp_3 = AllChem.GetMorganFingerprintAsBitVect(mol, 3).ToBitString()  # MorganFP_3

#         # Compute molprint2D
#         molprint2D = AllChem.GetMorganFingerprint(mol, radius=2, useFeatures=True).GetNonzeroElements()
#         molprint2D_str = ",".join(f"{k}:{v}" for k, v in molprint2D.items())  # convert to a string
#         # Append the results to the list
#         results.append(
#             [mol_formula, inchi, inchi_key] +
#             descriptor_values +
#             [rdk_fp, topo_fp, maccs_fp, atom_pairs_fp, topo_torsions_fp, morgan_fp_2, morgan_fp_3, molprint2D_str]
#         )

#     except Exception as e:
#         print(f"Failed to compute SMILES {smiles}, reason: {e}")
#         results.append([np.nan] * len(columns))

#     # Store the results in a DataFrame
#     features_df1 = pd.DataFrame(results, columns=columns)

# # Merge the raw data and the features
# df1 = pd.concat([df1, features_df1], axis=1)

# # Save to a CSV file
# df1.to_csv(output_file1, index=False)
# print(f"Feature extraction complete, results saved to {output_file1}")









# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns  # added seaborn import
# import time
# from sklearn.preprocessing import StandardScaler
# from sklearn.decomposition import PCA
# from sklearn.manifold import TSNE
# import umap.umap_ as umap
# from sklearn.cluster import KMeans
# from mpl_toolkits.mplot3d import Axes3D
# from scipy.stats import f_oneway
# import matplotlib.colors as mc
# import matplotlib
# import matplotlib.font_manager as fm
# from matplotlib.font_manager import FontProperties

# # Reset the matplotlib configuration
# matplotlib.rcParams.update(matplotlib.rcParamsDefault)
# font: Times New Roman via rcParams
# # Register the font with matplotlib
# fm.fontManager.addfont(font_path)
# matplotlib.rcParams['font.family'] = fm.FontProperties(fname=font_path).get_name()
# # font = fm.FontProperties(fname=font_path)
# # # Set the global font to Times New Roman
# # matplotlib.rcParams['font.family'] = 'Times New Roman'
# # matplotlib.rcParams['font.family'] = 'Arial'  # use the Arial font
# # Find a bold font and set the mapping
# # prop = fm.FontProperties(family=matplotlib.rcParams['font.family'], weight='bold')
# # matplotlib.rcParams['font.weight'] = 'bold'
# # matplotlib.rcParams['font.style'] = 'normal'
# # matplotlib.rcParams['font.family'] = prop.get_name()


# # Helper function: lighten a color
# def lighten_color(color, amount=0):
#     import matplotlib.colors as mc
#     import colorsys
#     try:
#         c = mc.cnames[color]
#     except:
#         c = color
#     c = colorsys.rgb_to_hls(*mc.to_rgb(c))
#     return colorsys.hls_to_rgb(c[0], 1 - amount * (1 - c[1]), c[2])

# # Helper function: generate colors that gradually lighten the original color
# def generate_gradient_colors(original_color, num_colors):
#     gradient_colors = []
#     for i in range(num_colors):
#         amount = i / (num_colors - 1) * 0.8  # maximum lightening amount is 0.8
#         lightened = lighten_color(original_color, amount)
#         gradient_colors.append(lightened)
#     return gradient_colors


# # ==================== Data preprocessing module ====================
# def process_csv_data(filepath):
#     """
#     Process the CSV table data
#     """
#     df = pd.read_csv(filepath)
#     df = df.drop(columns=["label"])
#     # Select numeric features
#     numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
#     features = df[numerical_cols]

#     # Handle NaN values: fill with the mean
#     features = features.fillna(features.mean())

#     # Standardize all features
#     scaler = StandardScaler()
#     scaled_features = scaler.fit_transform(features)

#     return scaled_features, features, df


# # ==================== Visualization module ====================
# def plot_embedding(features, cluster_labels, method_name, save_path=None, dim=2):
#     plt.figure(figsize=(12, 10))
#     if dim == 3:
#         ax = plt.axes(projection='3d')
#     else:
#         ax = plt.gca()
#     if dim == 3:
#         ax = plt.axes(projection='3d')
#         ax.view_init(elev=5, azim=55)  # adjust the elevation and azimuth of the 3D view
#     else:
#         ax = plt.gca()

#     # Define the colors and markers for cluster labels (customized for the unsupervised case)
#     colors = {0: 'red', 1: 'blue', 2: 'orange', 3: 'green', 4: 'purple', 5: 'cyan', 6: 'gray'}
#     markers = {0: 'o', 1: 'o', 2: 'o', 3: 'o', 4: 'o', 5: 'o', 6: 'o'}

#     unique_labels = np.unique(cluster_labels)
#     for ul in unique_labels:
#         idx = cluster_labels == ul
#         if dim == 3:
#             ax.scatter(
#                 features[idx, 0], features[idx, 1], features[idx, 2],
#                 c=colors[ul],
#                 marker=markers[ul],
#                 label=f'Cluster {ul + 1}',  # labels start from 1
#                 alpha=0.7,
#                 edgecolors='w',
#                 linewidths=0.5
#             )
#         else:
#             ax.scatter(
#                 features[idx, 0], features[idx, 1],
#                 c=colors[ul],
#                 marker=markers[ul],
#                 label=f'Cluster {ul + 1}',  # labels start from 1
#                 alpha=0.7,
#                 edgecolors='w',
#                 linewidths=0.5
#             )

#     ax.set_title(f'{method_name} Visualization', fontsize=14, weight='bold')
#     if dim == 3:
#         ax.set_xlabel('Component 2', labelpad=10, fontsize=14, weight='bold')
#         ax.set_xlim(8, 0)
#         ax.set_ylabel('Component 1', labelpad=10, fontsize=14, weight='bold')
#         ax.set_ylim(0, 8)
#         ax.set_zlabel('Component 3', labelpad=2, fontsize=14, weight='bold')
#         # Set the background of each 3D axis pane to white
#         ax.w_xaxis.set_pane_color((1.0, 1.0, 1.0))  # X-axis pane
#         ax.w_yaxis.set_pane_color((1.0, 1.0, 1.0))  # Y-axis pane
#         ax.w_zaxis.set_pane_color((1.0, 1.0, 1.0))  # Z-axis pane

#     else:
#         ax.set_xlabel('Component 1', fontsize=14, weight='bold')
#         ax.set_ylabel('Component 2', fontsize=14, weight='bold')

#     ax.grid(alpha=0.3)

#     # Adjust the tick label font size
#     if dim == 3:
#         ax.tick_params(axis='x', labelsize=12)
#         ax.tick_params(axis='y', labelsize=12)
#         ax.tick_params(axis='z', labelsize=12)
#     else:
#         ax.tick_params(axis='both', labelsize=14)

#     # Keep the legend on the right side consistently
#     if dim == 3:
#         ax.legend(
#             loc='upper left',
#             bbox_to_anchor=(1, 1),
#             title_fontsize=14,
#             fontsize=14
#         )

#     else:
#         ax.legend(
#             loc='upper left',
#             bbox_to_anchor=(1, 1),
#             title_fontsize=14,
#             fontsize=14
#         )
#     plt.subplots_adjust(left=0.08, right=0.85)  # adjust the left margin

#     if save_path:
#         plt.savefig(save_path)
#         # plt.savefig(save_path, dpi=800, bbox_inches='tight')
#     plt.show()

# # Draw and save a horizontal bar chart of cluster counts
# def plot_cluster_counts(cluster_labels, method_name, prefix='csv'):
#     colors = {0: 'red', 1: 'blue', 2: 'orange', 3: 'green', 4: 'purple', 5: 'cyan', 6: 'gray'}
#     unique_labels = np.arange(6)  # ensure the labels range from 0 to 5
#     counts = [np.sum(cluster_labels == i) for i in unique_labels]
#     labels = [f'Cluster {i + 1}' for i in unique_labels]

#     plt.figure(figsize=(10, 6))
#     bar_width = 0.6  # reduce the bar width
#     # lightened_colors = [lighten_color(colors[i], amount=0.8) for i in unique_labels[::-1]]
#     # alpha_value = 0.8  # set the opacity
#     # bars = plt.barh(labels[::-1], counts[::-1], color=lightened_colors, height=bar_width, alpha=alpha_value) 
#     #    
#     plt.xlabel('Counts', fontsize=14, fontweight='bold')  # bold x-axis label
#     plt.ylabel('Cluster Labels', fontsize=14, fontweight='bold')  # bold y-axis label
#     # plt.title(f'{method_name} Cluster Counts')

# # Generate the lightened colors (each label goes from dark to light)
#     lightened_colors = []
#     for label in unique_labels:
#         base_color = colors.get(label, 'gray')  # handle possibly missing labels
#         # Adjust amount to control the lightening (0 = original color, 1 = lightest)
#         lightened = lighten_color(base_color, amount=0.4) 
#         lightened_colors.append(lightened)

#     bars = plt.barh(
#         labels[::-1], 
#         counts[::-1], 
#         color=lightened_colors[::-1],  # reverse the order to match the labels
#         height=bar_width, 
#         alpha=0.8
#     )

#     # Add the cluster count at the end of each bar
#     font_size = 14  # set the font size
#     for bar in bars:
#         width = bar.get_width()
#         plt.text(width, bar.get_y() + bar.get_height()/2, f'{int(width)}', ha='left', va='center', fontsize=font_size)

#     plt.tight_layout()

#     save_path = f"results/SAR/Pomacea canaliculata/{prefix}_{method_name.lower().replace(' ', '_')}_cluster_counts.svg"
#     plt.savefig(save_path)
#     # plt.savefig(save_path, format='svg', dpi=800, bbox_inches='tight', pad_inches=0.1)
#     print(f"{method_name} cluster count bar chart saved to {save_path}")
#     plt.show()

# # Violin plot visualization module
# def plot_violinplots(key_features_with_labels, method_name, prefix='csv'):
#     """
#     Draw violin plots of the key features (grouped by cluster)
#     """
#     # Get the cluster label column name
#     cluster_col = [col for col in key_features_with_labels.columns if 'cluster_label' in col][0]
    
#     # Extract the cluster labels and convert them to 0-based indices
#     cluster_labels = key_features_with_labels[cluster_col].values - 1
    
#     # Define a color mapping consistent with the bar chart
#     colors = {0: 'red', 1: 'blue', 2: 'orange', 3: 'green', 4: 'purple', 5: 'cyan', 6: 'gray'}
    
#     # Generate the lightened colors (same as the bar chart)
#     unique_labels = np.unique(cluster_labels)
#     cluster_colors = [lighten_color(colors[label], amount=0.4) for label in unique_labels]

#     # Convert to long-format data
#     df_melt = key_features_with_labels.melt(
#         id_vars=[cluster_col],
#         var_name="Feature",
#         value_name="Value"
#     )
    
#     # Create the faceted violin plot
#     plt.figure(figsize=(22, 15))
#     g = sns.FacetGrid(
#         df_melt,
#         col="Feature",
#         col_wrap=5,  # 5 subplots per row
#         sharey=False,
#         height=4,
#         aspect=1.2
#     )
    
#     # Draw the violin plots
#     g = g.map_dataframe(
#         sns.violinplot,
#         x=cluster_col,
#         y="Value",
#         palette=cluster_colors,  # use the lightened colors
#         saturation=0.8,
#         linewidth=0.5
#     )
    
#     # Set the axis labels and titles
#     g.set_titles(col_template="{col_name}", size=14, weight='bold')
#     g.set_axis_labels("Cluster", "Feature Value", fontsize=14)

#     for ax in g.axes.flat:
#       ax.tick_params(axis='both', labelsize=13)  # set the tick font size to 14

#     # Adjust the layout
#     plt.subplots_adjust(top=0.9, hspace=0.3, wspace=0.2)
#     g.fig.suptitle(f'Key Features Distribution by Cluster', 
#                   fontsize=18, weight='bold', y=0.98)
    
#    # Save the figure
#     save_path = f"results/SAR/Pomacea canaliculata/{prefix}_{method_name.lower().replace(' ', '_')}_violinplots.svg"
#     plt.savefig(save_path)
#     # plt.savefig(save_path, format='svg', dpi=800, bbox_inches='tight', pad_inches=0.1)
#     print(f"{method_name} key feature violin plot saved to {save_path}")
#     plt.close()

# # ==================== Dimensionality reduction module ====================
# def dimension_reduction_analysis(features, original_features, df, prefix='csv'):
#     """
#     Run 2D and 3D dimensionality reduction analysis, supporting:
#     - PCA (2D/3D)
#     - t-SNE (2D/3D)
#     - UMAP (2D/3D)
#     """
#     method_configs = [
#         # # 2D configuration
#         # {'name': 'PCA', 'model': PCA, 'n_components': 2, 'args': {}},
#         # {'name': 't-SNE', 'model': TSNE, 'n_components': 2,
#         #  'args': {'perplexity': 8, 'n_iter': 600, 'random_state': 50}},
#         {'name': 'UMAP', 'model': umap.UMAP, 'n_components': 2,
#          'args': {'n_neighbors': 10, 'min_dist': 0.01, 'random_state': 65}},  # tune the UMAP parameters

#         # # 3D configuration
#         # {'name': 'PCA 3D', 'model': PCA, 'n_components': 3, 'args': {}},
#         # {'name': 't-SNE 3D', 'model': TSNE, 'n_components': 3,
#         #  'args': {'perplexity': 8, 'n_iter': 600, 'random_state': 50}},
#         # {'name': 'UMAP 3D', 'model': umap.UMAP, 'n_components': 3,
#         #  'args': {'n_neighbors': 10, 'min_dist': 0.05, 'random_state': 70}},  # tune the UMAP parameters
#     ]

#     if features.shape[1] > 50:
#         pca_pre = PCA(n_components=50)
#         features = pca_pre.fit_transform(features)

#     for config in method_configs:
#         if config['model'] == PCA:
#             model = PCA(n_components=config['n_components'])
#         elif config['model'] == TSNE:
#             model = TSNE(n_components=config['n_components'], **config['args'])
#         elif config['model'] == umap.UMAP:
#             model = umap.UMAP(n_components=config['n_components'], **config['args'])

#         start_time = time.time()
#         embedding = model.fit_transform(features)
#         elapsed = time.time() - start_time
#         print(f"{config['name']} elapsed time: {elapsed:.1f} s")

#         # K-means clustering analysis
#         kmeans = KMeans(n_clusters=6, random_state=70)
#         kmeans_labels = kmeans.fit_predict(embedding)

#         dim_suffix = '3d' if config['n_components'] == 3 else '2d'
#         save_path = f"results/SAR/Pomacea canaliculata/{prefix}_{config['name'].lower().replace(' ', '_')}_viz.svg"
#         plot_embedding(
#             embedding,
#             kmeans_labels,
#             method_name=config['name'],
#             save_path=save_path,
#             dim=config['n_components']
#         )

#         # Draw and save a horizontal bar chart of cluster counts
#         plot_cluster_counts(kmeans_labels, config['name'], prefix)

#         if 'UMAP' in config['name']:
#             # Extract the key features
#             f_values = []
#             num_features = features.shape[1]
#             for i in range(num_features):
#                 feature_data = [features[kmeans_labels == label, i] for label in np.unique(kmeans_labels)]
#                 f_value, _ = f_oneway(*feature_data)
#                 f_values.append(f_value)

#             # Select the top 10 features with the largest F values as key features
#             top_features_indices = np.argsort(f_values)[-10:][::-1]
#             print(f"{config['name']} key feature indices after clustering: {top_features_indices}")

#             # Map to the original data, extract and save
#             key_features = original_features.iloc[:, top_features_indices]
#             save_path_key_features = f"results/SAR/Pomacea canaliculata/{prefix}_{config['name'].lower().replace(' ', '_')}_key_features.csv"
#             key_features.to_csv(save_path_key_features, index=False)
#             print(f"{config['name']} key features saved to {save_path_key_features}")

#             # Map the cluster labels to the original data and save
#             df_with_labels = df.copy()
#             df_with_labels[f'{config["name"]}_cluster_label'] = kmeans_labels + 1
#             save_path_with_labels = f"results/SAR/Pomacea canaliculata/{prefix}_{config['name'].lower().replace(' ', '_')}_with_labels.csv"
#             df_with_labels.to_csv(save_path_with_labels, index=False)
#             print(f"{config['name']} cluster labels mapped to the original data and saved to {save_path_with_labels}")

#             # Add the cluster labels to the key features
#             key_features_with_labels = key_features.copy()
#             key_features_with_labels[f'{config["name"]}_cluster_label'] = kmeans_labels + 1

#             # Draw the violin plot (moved here)
#             plot_violinplots(
#                 key_features_with_labels=key_features_with_labels,
#                 method_name=config['name'],
#                 prefix=prefix
#             )

#             # Save to separate sheets by cluster label
#             save_path_multi_sheet = f"results/SAR/Pomacea canaliculata/{prefix}_{config['name'].lower().replace(' ', '_')}_key_features_multi_sheet.xlsx"
#             with pd.ExcelWriter(save_path_multi_sheet) as writer:
#                 for label in np.unique(kmeans_labels + 1):
#                     subset = key_features_with_labels[key_features_with_labels[f'{config["name"]}_cluster_label'] == label]
#                     subset.to_excel(writer, sheet_name=f'Cluster_{label}', index=False)
#             print(f"{config['name']} key features saved to separate sheets by cluster label: {save_path_multi_sheet}")


# # ==================== Main program ====================
# if __name__ == "__main__":
#     # Read and preprocess the CSV data
#     csv_features, original_features, df = process_csv_data(r'results/SAR/Pomacea canaliculata/Pomacea canaliculata compounds analysis data2.csv')
#     # Run the dimensionality reduction analysis and save the visualization results
#     dimension_reduction_analysis(csv_features, original_features, df, prefix='csv')





# # # Labeled molecular graph extraction
# import pandas as pd
# import numpy as np
# from rdkit import Chem
# import torch
# from torch_geometric.data import Data
# import networkx as nx
# from rdkit.Chem import Draw
# import os
# import concurrent.futures
# from sklearn.cluster import KMeans
# from sklearn.decomposition import PCA
# import matplotlib.pyplot as plt

# # Load the data
# input_file = str(DATASET_DIR / "Pomacea canaliculata compounds analysis data.xlsx")  # input compound table, must contain a SMILES column
# output_file_gnn = str(RESULTS_DIR / "SAR" / "Pomacea canaliculata" / "gnn" / "pc-gnn.pt")  # output GNN format
# output_image_folder = str(RESULTS_DIR / "SAR" / "Pomacea canaliculata" / "gnn")  # output GNN image folder

# # Read the table
# df = pd.read_excel(input_file) if str(input_file).endswith(('.xlsx', '.xls')) else pd.read_csv(input_file)

# # Ensure the data contains a 'smiles' column
# if 'smiles' not in df.columns:
#     raise ValueError("The input table must contain a 'smiles' column!")

# # List used to store the GNN graph data
# graph_data = []
# labels = []  # renamed the variable to avoid overwriting

# # Output GNN image folder
# os.makedirs(output_image_folder, exist_ok=True)

# # Atom type mapping dictionary
# ATOM_TYPE_MAPPING = {'C':1, 'N':2, 'O':3, 'F':4, 'P':5, 'S':6, 'Cl':7, 'Br':8, 'I':9}

# for idx, row in df.iterrows():
#     smiles = row['smiles']
#     current_label = int(row['label'])  # use a temporary variable to store the current label

#     try:
#         # Molecule object processing
#         mol = Chem.MolFromSmiles(smiles)
#         if not mol:
#             raise ValueError("Invalid SMILES")
#         Chem.SanitizeMol(mol)
        
#         # Build the molecular graph
#         G = nx.Graph()
        
#         # Add node features
#         for atom in mol.GetAtoms():
#             features = [
#                 ATOM_TYPE_MAPPING.get(atom.GetSymbol(), 0),  # atom type
#                 atom.GetDegree(),                            # degree
#                 atom.GetImplicitValence()                    # implicit valence
#             ]
#             G.add_node(atom.GetIdx(), features=features)
        
#         # Add edge features
#         for bond in mol.GetBonds():
#             i = bond.GetBeginAtomIdx()
#             j = bond.GetEndAtomIdx()
#             bond_type = bond.GetBondTypeAsDouble()
#             G.add_edge(i, j, bond_type=bond_type)
        
#         # Convert to PyG format
#         edge_index = []
#         edge_attr = []
#         for u, v, data in G.edges(data=True):
#             # Bidirectional edges
#             edge_index.extend([[u, v], [v, u]])  
#             # Edge features: bond type + aromaticity
#             edge_features = [data['bond_type'], bond.GetIsAromatic()]
#             edge_attr.extend([edge_features, edge_features])
        
#         # Build the data object
#         data = Data(
#             x = torch.tensor([n[1]['features'] for n in G.nodes(data=True)], dtype=torch.float),
#             edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
#             edge_attr = torch.tensor(edge_attr, dtype=torch.float),
#             y = torch.tensor([current_label], dtype=torch.long)  # use the current label
#         )
        
#         # Save the data and labels
#         graph_data.append(data)
#         labels.append(current_label)  # append to the label list

#         # Generate the labeled molecule image
#         img = Draw.MolToImage(mol)
#         img.save(os.path.join(output_image_folder, f"mol_{idx}_L1-{current_label}.png"))

#     except Exception as e:
#         print(f"Processing failed: {smiles}, error: {str(e)}")
#         continue

# # Save the dataset
# torch.save(graph_data, output_file_gnn)

# # Generate a statistics report
# stats = pd.DataFrame({
#     'Generated Labels': labels,
# })

# print(f"\nTotal samples: {len(df)}, valid samples: {len(graph_data)}")
# print(f"GNN data saved to: {output_file_gnn}")















import torch
import numpy as np
from sklearn.cluster import SpectralClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import TSNE
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem import AllChem
from rdkit import DataStructs
import matplotlib.pyplot as plt
import pandas as pd
from rdkit import Chem
from sklearn.metrics import silhouette_samples
from sklearn.preprocessing import StandardScaler
import umap
from sklearn.metrics import pairwise_distances
import seaborn as sns
from torch_geometric.data import Data
from torch.serialization import add_safe_globals
from sklearn.decomposition import PCA  # added PCA for feature dimensionality reduction
from matplotlib.colors import ListedColormap
import matplotlib
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties

add_safe_globals([Data])

# Reset the matplotlib configuration
matplotlib.rcParams.update(matplotlib.rcParamsDefault)
matplotlib.rcParams['font.family'] = 'Times New Roman'


def enhanced_feature_extractor(graph_data, smiles_list):
    """Enhanced feature extraction: includes topological descriptors and fingerprint features"""
    feature_list = []
    for data, smiles in zip(graph_data, smiles_list):
        mol = Chem.MolFromSmiles(smiles)

        # Basic graph features
        node_feat = data.x.mean(dim=0).numpy()
        edge_feat = data.edge_attr.mean(dim=0).numpy()

        # Topological descriptors
        topo_feat = [
            Descriptors.NumAromaticRings(mol),  # number of aromatic rings
            Descriptors.TPSA(mol),              # polar surface area
            Descriptors.MolLogP(mol),            # lipophilicity
            Descriptors.NumRotatableBonds(mol),  # rotatable bonds
            Descriptors.MolWt(mol),             # molecular weight
            Descriptors.NumHDonors(mol),        # number of hydrogen bond donors
            Descriptors.NumHAcceptors(mol),     # number of hydrogen bond acceptors
            rdMolDescriptors.CalcNumAtoms(mol), # total atom count
            rdMolDescriptors.CalcNumHeteroatoms(mol) # heteroatom count
        ]

        # RDK fingerprint features (Morgan fingerprint)
        fp = AllChem.GetHashedMorganFingerprint(mol, 2, nBits=2048)
        fp_array = np.zeros((2048,))
        DataStructs.ConvertToNumpyArray(fp, fp_array)

        # Merge the features
        combined_feat = np.concatenate([node_feat, edge_feat, topo_feat, fp_array])
        feature_list.append(combined_feat)

    return np.array(feature_list)

def dynamic_constraint_matrix(X, y, base_alpha=0.7):
    """Generate the dynamic constraint matrix"""
    # Compute the label coverage
    label_coverage = np.sum(y != -1) / len(y)

    # Dynamically adjust the parameters for a more flexible alpha
    alpha = base_alpha + 0.8 * label_coverage  # adjustment coefficient
    k = int(np.sqrt(len(X)))                   # adaptive number of neighbors

    # Build the similarity matrix
    X_normalized = X / np.linalg.norm(X, axis=1, keepdims=True)
    sim_matrix = X_normalized @ X_normalized.T

    # Inject the dynamic constraints
    labeled_mask = (y != -1)
    for i in range(len(y)):
        for j in range(len(y)):
            if labeled_mask[i] and labeled_mask[j]:
                if y[i] == y[j]:
                    sim_matrix[i,j] = min(1.0, sim_matrix[i,j] + alpha)
                else:
                    sim_matrix[i,j] = max(0.0, sim_matrix[i,j] - alpha)

    # Adaptive sparsification
    nbrs = NearestNeighbors(n_neighbors=k).fit(X)
    return sim_matrix * nbrs.kneighbors_graph(X).toarray()

def supervised_tsne(X, y, perplexity=30):
    """Supervised t-SNE implementation (adjusts the distance matrix using labels)"""
    # Create the label similarity matrix
    y_sim = np.array([y == y_i for y_i in y], dtype=float)

    # Adjust the distance matrix
    distances = pairwise_distances(X)
    adjusted_dist = distances * (1 - y_sim) + distances * 0.4 * y_sim

    # Run t-SNE
    tsne = TSNE(n_components=2,
                perplexity=perplexity,
                metric='precomputed',
                random_state=50,
                init='random')
    return tsne.fit_transform(adjusted_dist)

def supervised_umap(X, y):
    """Supervised UMAP implementation"""
    return umap.UMAP(n_components=2,
                    n_neighbors=15,
                    min_dist=0.1,
                    target_metric='categorical',
                    target_weight=0.5,
                    random_state=42).fit_transform(X, y=y)

def visualize_supervised_clusters(X, labels, true_labels, method='tsne', title_prefix=""):
    """Supervised manifold learning visualization"""
    plt.figure(figsize=(18, 6))

    # Run supervised dimensionality reduction
    if method == 'tsne':
        X_emb = supervised_tsne(X, true_labels)
        title_suffix = "Supervised t-SNE"
    elif method == 'umap':
        X_emb = supervised_umap(X, true_labels)
        title_suffix = "UMAP"
    else:
        raise ValueError("Unsupported method")

    # True label distribution
    plt.subplot(131)
    scatter = plt.scatter(X_emb[:, 0], X_emb[:, 1], c=true_labels,
                         cmap='rainbow', alpha=0.7, edgecolors='w')
    cbar = plt.colorbar(scatter)
    cbar.set_label('True Labels', fontsize=14)
    cbar.ax.tick_params(labelsize=14)  # adjust the colorbar tick font
    plt.title(f"{title_prefix}True Labels ({title_suffix})", fontsize=14, fontweight='bold')
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    # Clustering result
    plt.subplot(132)
    scatter = plt.scatter(X_emb[:, 0], X_emb[:, 1], c=labels,
                        cmap='bwr', alpha=0.7, edgecolors='w')
    cbar = plt.colorbar(scatter)
    cbar.set_label('Cluster Labels', fontsize=14)
    cbar.ax.tick_params(labelsize=14)  # adjust the colorbar tick font
    plt.title(f"{title_prefix}Clustering Result ({title_suffix})", fontsize=14, fontweight='bold')
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    # Confidence visualization
    plt.subplot(133)
    sil_values = silhouette_samples(X, labels)
     # Add vmin=0 and vmax=1 to limit the colorbar range
    sc = plt.scatter(X_emb[:, 0], X_emb[:, 1], c=sil_values,
                   cmap='coolwarm', alpha=0.7, edgecolors='w', vmin=0.01, vmax=0.08)
    cbar = plt.colorbar(sc)
    cbar.set_label('Silhouette Coefficient', fontsize=14)
    cbar.ax.tick_params(labelsize=14)  # adjust the colorbar tick font
    plt.title(f"{title_prefix}Cluster Confidence ({title_suffix})", fontsize=14, fontweight='bold')
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    plt.tight_layout()
    plt.savefig(str(RESULTS_DIR / "SAR" / "Pomacea canaliculata" / f"{title_prefix.lower()}_{method}.svg"))
    plt.savefig(str(RESULTS_DIR / "SAR" / "Pomacea canaliculata" / f"{title_prefix.lower()}_{method}.png"), dpi=900)
    plt.show()

def main():
    file_path = str(RESULTS_DIR / "SAR" / "Pomacea canaliculata" / "gnn" / "pc-gnn.pt")

    try:
        # Try loading with weights_only=True
        graph_data = torch.load(file_path, weights_only=True)
    except _pickle.UnpicklingError:
        print("Loading with weights_only=True failed, trying weights_only=False...")
        # If that fails, reload with weights_only=False
        graph_data = torch.load(file_path, weights_only=False)
    df = pd.read_excel(DATASET_DIR / "Pomacea canaliculata compounds analysis data.xlsx")

    # Enhanced feature extraction
    X = enhanced_feature_extractor(graph_data, df['smiles'])

    # Feature standardization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA dimensionality reduction to shrink the feature space and remove noise
    pca = PCA(n_components=0.95)  # retain 95% of the variance
    X_pca = pca.fit_transform(X_scaled)

    y = np.array([data.y.item() for data in graph_data])

    # Build the dynamic constraint matrix
    sim_matrix = dynamic_constraint_matrix(X_pca, y)

    # Added visualization of the similarity matrix
    plt.figure(figsize=(10, 8))
    # Get the viridis colormap
    viridis_cmap = plt.get_cmap('viridis')
    # Create a new colormap with adjusted opacity
    new_cmap = ListedColormap(viridis_cmap(np.linspace(0, 1, 256)) * [1, 1, 1, 0.5])
    sns.heatmap(sim_matrix[:20, :20], cmap=new_cmap)
    plt.title("Similarity Matrix Subset", fontsize=14, fontweight='bold')
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.savefig(str(RESULTS_DIR / "SAR" / "Pomacea canaliculata" / "sim_matrix_heatmap.svg"))
    plt.close()  # prevent memory leaks

    # Optimized spectral clustering (tuned parameters)
    spectral = SpectralClustering(
        n_clusters=2,
        affinity='precomputed',
        assign_labels='discretize',
        random_state=50,
        n_init=100,
        gamma=0.1  # adjust the influence of the similarity matrix
    )
    cluster_labels_spectral = spectral.fit_predict(sim_matrix)

    # Try KMeans clustering
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_labels_kmeans = kmeans.fit_predict(X_pca)

    # Overall evaluation - spectral clustering
    labeled_idx = (y != -1)
    if sum(labeled_idx) > 0:
        ari_spectral = adjusted_rand_score(y[labeled_idx], cluster_labels_spectral[labeled_idx])
        sil_score_spectral = silhouette_score(X_pca, cluster_labels_spectral)
        print(f"Evaluation metrics after spectral clustering optimization:\nARI: {ari_spectral:.3f}\nSilhouette: {sil_score_spectral:.3f}")

        # Overall evaluation - KMeans
        ari_kmeans = adjusted_rand_score(y[labeled_idx], cluster_labels_kmeans[labeled_idx])
        sil_score_kmeans = silhouette_score(X_pca, cluster_labels_kmeans)
        print(f"KMeans evaluation metrics:\nARI: {ari_kmeans:.3f}\nSilhouette: {sil_score_kmeans:.3f}")

    # Visualization - spectral clustering
    # visualize_supervised_clusters(X_pca, cluster_labels_spectral, y, method='tsne', title_prefix="Spectral ")
    visualize_supervised_clusters(X_pca, cluster_labels_spectral, y, method='umap', title_prefix="Spectral ")

    # # Visualization - KMeans
    # visualize_supervised_clusters(X_pca, cluster_labels_kmeans, y, method='tsne', title_prefix="KMeans-")
    # visualize_supervised_clusters(X_pca, cluster_labels_kmeans, y, method='umap', title_prefix="KMeans-")

if __name__ == "__main__":
    import _pickle
    main()
