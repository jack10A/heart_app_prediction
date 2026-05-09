import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from data_utils import load_clean_cardio_data, scale_features, split_features_target


PCA_DATA_PATH = "cardio_pca.csv"

# Load the cleaned cardiovascular dataset from Step 1
df = load_clean_cardio_data()
X, y = split_features_target(df)

# Standardize features before PCA
X_scaled, scaler = scale_features(X)

# Apply PCA and inspect explained variance
pca = PCA()
X_pca = pca.fit_transform(X_scaled)
explained_variance = pca.explained_variance_ratio_
cumulative_variance = explained_variance.cumsum()

# Scree plot
plt.figure(figsize=(8, 5))
plt.bar(
    range(1, len(explained_variance) + 1),
    explained_variance,
    alpha=0.7,
    align="center",
    label="Individual explained variance",
)
plt.step(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance,
    where="mid",
    label="Cumulative explained variance",
    color="red",
)
plt.xlabel("Principal Components")
plt.ylabel("Explained Variance Ratio")
plt.title("PCA - Explained Variance")
plt.legend()
plt.show()

# Keep components that explain around 90% of the variance
n_components = np.argmax(cumulative_variance >= 0.9) + 1
print(f"Optimal number of components: {n_components}")

pca_final = PCA(n_components=n_components)
X_pca_final = pca_final.fit_transform(X_scaled)

# 2D scatter plot of first two principal components
plt.figure(figsize=(8, 6))
plt.scatter(X_pca_final[:, 0], X_pca_final[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=30)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA - First Two Principal Components")
plt.colorbar(label="Cardio Disease")
plt.show()

# 3D scatter plot of first three principal components when available
if X_pca_final.shape[1] >= 3:
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(
        X_pca_final[:, 0],
        X_pca_final[:, 1],
        X_pca_final[:, 2],
        c=y,
        cmap="coolwarm",
        edgecolor="k",
        s=30,
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title("PCA - First Three Principal Components")
    fig.colorbar(sc, ax=ax, label="Cardio Disease")
    plt.show()

# Save PCA-transformed dataset
pca_df = pd.DataFrame(X_pca_final, columns=[f"PC{i + 1}" for i in range(X_pca_final.shape[1])])
pca_df["cardio"] = y.values
pca_df.to_csv(PCA_DATA_PATH, index=False)
print(f"PCA-transformed dataset saved as {PCA_DATA_PATH}")
