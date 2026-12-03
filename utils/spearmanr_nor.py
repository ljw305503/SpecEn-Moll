from pathlib import Path

from sklearn.preprocessing import MinMaxScaler
import numpy as np
from scipy.stats import spearmanr
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "SAR" / "combing"


def main():
    # Set the global font to Times New Roman
    plt.rcParams['font.family'] = 'Times New Roman'

    # Read the CSV file
    df = pd.read_csv(SRC / "all compounds analysis3.csv", encoding="utf-8-sig")
    # df["Activity Classification 1"] = df["Activity Classification 1"].replace({0: "00", 1: "01"})
    # Target column: activity label (older tables use lable, newer tables use label)
    target_col = "lable" if "lable" in df.columns else "label"

    # Select numeric columns (exclude non-numeric ones)
    numeric_cols = df.select_dtypes(include=['number']).columns

    # Exclude the columns that should not be normalized
    exclude_cols = ['lable', 'label', 'Number']

    # Further exclude binary columns (those containing only 0 and 1)
    binary_cols = [col for col in numeric_cols if set(df[col].dropna().unique()).issubset({0, 1})]

    # Columns to normalize = all numeric columns - excluded columns
    normalize_cols = [col for col in numeric_cols if col not in exclude_cols + binary_cols]

    # Initialize MinMaxScaler
    scaler = MinMaxScaler()

    # Normalize the selected columns
    df[normalize_cols] = scaler.fit_transform(df[normalize_cols])

    print(df.head())  # Inspect the normalized data


    # Compute the Spearman correlation of every column with the target column
    correlations = {}
    for col in df.columns:
        if col != target_col:  # Exclude self-correlation
            corr, p_value = spearmanr(df[col], df[target_col])
            correlations[col] = (corr, p_value)

    # Convert to a DataFrame for convenience
    corr_df = pd.DataFrame.from_dict(correlations, orient='index', columns=["Spearman Corr", "p-value"])

    # Sort by correlation coefficient
    corr_df = corr_df.sort_values(by="Spearman Corr", ascending=False)

    # # Print the results
    # # print(corr_df)
    # sns.pairplot(df, hue="Activity Classification 1", vars=normalize_cols, diag_kind="kde")
    # plt.show()

    # Show only the top 20 most correlated features (drop unneeded columns)
    top_n = 20
    corr_df_top = corr_df.drop(index=["Activity Classification 2", "10mg"], errors="ignore").head(top_n)

    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Color mapping
    colors = sns.color_palette("Spectral", len(corr_df_top))

    # Draw a bar chart of the Spearman correlation coefficients
    ax1.barh(corr_df_top.index, corr_df_top["Spearman Corr"], color=colors, alpha=0.7)
    ax1.set_xlabel("Spearman Correlation", fontsize=14)
    ax1.set_ylabel("Features", fontsize=14)
    ax1.set_title(f"Top {top_n} Spearman Correlations with lable", fontsize=16)
    ax1.invert_yaxis()  # Put the most correlated features at the top

    # Add value labels (correlation coefficients)
    for i, v in enumerate(corr_df_top["Spearman Corr"]):
        ax1.text(v, i, f"{v:.2f}", ha="left", va="center", fontsize=12)

    # Create a second axis for the p-value
    ax2 = ax1.twiny()
    ax2.scatter(corr_df_top["p-value"], corr_df_top.index, color='black', label="p-value", marker='o', s=50)
    ax2.set_xlabel("p-value (log scale)", fontsize=14)
    ax2.set_xscale("log")  # Use a log scale to avoid crowding when p-values are large

    # Add a legend
    ax2.legend(loc="lower right")

    # Save the figure
    plt.savefig(SRC / "spearman_correlation_with_pvalue.png", dpi=800, bbox_inches="tight")
    plt.savefig(SRC / "spearman_correlation_with_pvalue.svg")
    plt.close('all')

    # Extract the top 5 most positively correlated features
    positive_corr_df = corr_df[corr_df['Spearman Corr'] < 0]
    top_positive_features = positive_corr_df.index[:5]

    if len(top_positive_features) == 0:
        print("No positively correlated features; nothing to plot")
    else:
        plt.figure(figsize=(15, 6))
        for i, feature in enumerate(top_positive_features):
            plt.subplot(1, len(top_positive_features), i+1)
            # Reshape the data
            temp_df = df[[feature, target_col]].melt(id_vars=target_col, value_vars=feature)
            temp_df.rename(columns={'value': feature}, inplace=True)
            # Draw a raincloud plot (violin + swarm + box plot combined)
            sns.violinplot(
                data=temp_df, x=target_col, y=feature, hue=target_col,
                palette={0: '#7DF9FF', 1: '#F8C8DC'},  # The keys here are numeric
                split=True, inner=None
            )
            sns.swarmplot(
                data=temp_df, x=target_col, y=feature, hue=target_col,
                palette={0: 'blue', 1: 'red'},  # Updated here as well
                dodge=True, size=3
            )
            sns.boxplot(
                data=temp_df, x=target_col, y=feature, hue=target_col,
                palette={0: '#7DF9FF', 1: '#F8C8DC'},  # Updated here as well
                width=0.2, notch=True
            )
            plt.title(feature, fontsize=14)
            plt.xlabel(target_col, fontsize=12)
            plt.ylabel(feature, fontsize=12)
            plt.legend([], frameon=False)  # Hide duplicate legends
        plt.tight_layout()
        # plt.show()

        plt.savefig(SRC / "raincloud_plots2.png", dpi=600, bbox_inches="tight")
        plt.savefig(SRC / "raincloud_plots2.svg", bbox_inches="tight")
        plt.close('all')


if __name__ == "__main__":
    main()
