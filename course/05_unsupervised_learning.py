import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from data_utils import load_clean_cardio_data, scale_features, split_features_target


PCA_DATA_PATH = "cardio_pca.csv"


def plot_kmeans_clusters(X, kmeans_model, clusters, dataset_name):
    X_values = X.to_numpy() if hasattr(X, "to_numpy") else X

    if X_values.shape[1] > 2:
        reducer = PCA(n_components=2, random_state=42)
        X_plot = reducer.fit_transform(X_values)
        centers_plot = reducer.transform(kmeans_model.cluster_centers_)
        x_label = "PCA Component 1"
        y_label = "PCA Component 2"
    else:
        X_plot = X_values[:, :2]
        centers_plot = kmeans_model.cluster_centers_[:, :2]
        x_label = "Feature 1"
        y_label = "Feature 2"

    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(
        X_plot[:, 0],
        X_plot[:, 1],
        c=clusters,
        cmap="viridis",
        alpha=0.6,
        s=20,
    )
    plt.scatter(
        centers_plot[:, 0],
        centers_plot[:, 1],
        c="red",
        marker="X",
        s=180,
        label="Cluster Centers",
    )
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(f"K-Means Cluster Graph - {dataset_name}")
    plt.legend()
    plt.colorbar(scatter, label="Cluster")
    plt.show()


def clustering_analysis(X, y, dataset_name):
    print(f"\n===== {dataset_name} =====")

    # K-Means elbow method
    wcss = []
    for k in range(1, 11):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)

    plt.figure(figsize=(5, 4))
    plt.plot(range(1, 11), wcss, "bo-")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("WCSS")
    plt.title(f"Elbow Method - {dataset_name}")
    plt.show()

    # Final K-Means with k=2 for disease/no disease comparison
    kmeans_final = KMeans(n_clusters=2, random_state=42, n_init=10)
    clusters_kmeans = kmeans_final.fit_predict(X)
    ari_kmeans = adjusted_rand_score(y, clusters_kmeans)
    print(f"Adjusted Rand Index (K-Means vs Target): {ari_kmeans:.4f}")
    plot_kmeans_clusters(X, kmeans_final, clusters_kmeans, dataset_name)

    # Hierarchical clustering on a sample to keep the dendrogram readable
    sample_size = min(1000, len(X))
    X_sample = X[:sample_size]
    y_sample = y.iloc[:sample_size] if hasattr(y, "iloc") else y[:sample_size]

    linked = linkage(X_sample, method="ward")

    plt.figure(figsize=(8, 5))
    dendrogram(linked, truncate_mode="level", p=5)
    plt.title(f"Hierarchical Clustering Dendrogram - {dataset_name}")
    plt.xlabel("Samples")
    plt.ylabel("Distance")
    plt.show()

    clusters_hier = fcluster(linked, t=2, criterion="maxclust")
    ari_hier = adjusted_rand_score(y_sample, clusters_hier)
    print(f"Adjusted Rand Index (Hierarchical vs Target): {ari_hier:.4f}")


# Original cleaned dataset
df = load_clean_cardio_data()
X_original, y_true = split_features_target(df)
X_original_scaled, scaler = scale_features(X_original)

# PCA dataset
pca_df = pd.read_csv(PCA_DATA_PATH)
X_pca = pca_df.drop("cardio", axis=1)
y_pca = pca_df["cardio"].astype(int)

clustering_analysis(X_original_scaled, y_true, "Original Cleaned Dataset")
clustering_analysis(X_pca, y_pca, "PCA Dataset")
