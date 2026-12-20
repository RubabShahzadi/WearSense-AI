
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.decomposition import PCA

from data_loader import load_dataset, DATA_DIR


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# Load training dataset
X_train, y_train, subjects_train = load_dataset("train")

# Activity labels
activity_labels = pd.read_csv(
    DATA_DIR / "activity_labels.txt",
    sep=r"\s+",
    header=None,
    names=["activity_id", "activity_name"]
)

label_map = dict(zip(
    activity_labels["activity_id"],
    activity_labels["activity_name"]
))

y_names = y_train.map(label_map)

print("WEARSENSE AI - EXPLORATORY DATA ANALYSIS")
print("=" * 50)


# 1. Activity distribution
plt.figure(figsize=(11, 6))

activity_counts = y_names.value_counts()

sns.barplot(
    x=activity_counts.index,
    y=activity_counts.values
)

plt.title("Distribution of Human Activities", fontsize=15)
plt.xlabel("Activity")
plt.ylabel("Number of Samples")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "activity_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()


# 2. Sensor feature distributions
selected_features = [
    "tBodyAcc-mean()-X",
    "tBodyAcc-mean()-Y",
    "tBodyAcc-mean()-Z",
    "tBodyAcc-std()-X"
]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for feature, ax in zip(selected_features, axes.flatten()):
    sns.histplot(
        X_train[feature],
        bins=40,
        kde=True,
        ax=ax
    )
    ax.set_title(feature)
    ax.set_xlabel("Sensor value")
    ax.set_ylabel("Frequency")

fig.suptitle(
    "Distribution of Selected Body Accelerometer Features",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "feature_distributions.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()


# 3. PCA visualization
print("\nRunning PCA dimensionality reduction...")

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_train)

pca_df = pd.DataFrame({
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "Activity": y_names.values
})

plt.figure(figsize=(11, 8))

sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="Activity",
    alpha=0.55,
    s=18
)

explained = pca.explained_variance_ratio_.sum() * 100

plt.title(
    f"PCA Projection of Human Activities "
    f"({explained:.2f}% Variance Explained)",
    fontsize=14
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Activity", bbox_to_anchor=(1.02, 1))
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "pca_activity_projection.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()


print("\nEDA completed successfully!")
print("Explained variance by first two PCA components:",
      f"{explained:.2f}%")

print("\nGenerated figures:")
print("- activity_distribution.png")
print("- feature_distributions.png")
print("- pca_activity_projection.png")

print("\nSaved in:", RESULTS_DIR)
