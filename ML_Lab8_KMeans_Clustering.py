# ML Lab – Assignment 8: K-Means Clustering
# Janhavi Kendre | PEC2026106 | ML Lab (24PCMEC103L)
# Paste into one Colab/Jupyter cell (or one cell per section) and run.

from IPython.display import display


# ===== Step 0: Import libraries =====
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_blobs, load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA


# ===== A.1 Create the data =====
X, y_true = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=42)
print('Shape:', X.shape)
plt.figure(figsize=(6, 4.5))
plt.scatter(X[:, 0], X[:, 1], s=15, color='grey')
plt.title('Unlabelled data')
plt.xlabel('Feature 1'); plt.ylabel('Feature 2')
plt.show()


# ===== A.2 The K-Means algorithm =====
def kmeans_scratch(X, k, max_iters=100, seed=42):
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), k, replace=False)]          # Step 2: random initial centroids
    for it in range(max_iters):
        distances = np.linalg.norm(X[:, None] - centroids, axis=2) # distance of every point to every centroid
        labels = np.argmin(distances, axis=1)                      # Step 3: nearest centroid
        new_centroids = np.array([X[labels == j].mean(axis=0) for j in range(k)])  # Step 4: mean
        if np.allclose(new_centroids, centroids):                  # Step 5: stop when nothing moves
            break
        centroids = new_centroids
    inertia = np.sum((X - centroids[labels]) ** 2)
    return labels, centroids, inertia, it + 1

# K-Means depends on the random start, so run it 10 times and keep the lowest inertia
best = None
for seed in range(10):
    result = kmeans_scratch(X, k=3, seed=seed)
    print(f'Run {seed}: inertia = {result[2]:.2f}, iterations = {result[3]}')
    if best is None or result[2] < best[2]:
        best = result

labels, centroids, inertia, n_iter = best
print('\nBest run converged in', n_iter, 'iterations')
print('Centroids:\n', centroids.round(3))
print('Inertia (WCSS):', round(inertia, 3))
print('Points per cluster:', np.bincount(labels))


# ===== A.3 Plot the clusters =====
plt.figure(figsize=(6, 4.5))
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=15)
plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=200, label='Centroids')
plt.title('K-Means from scratch (k = 3)')
plt.xlabel('Feature 1'); plt.ylabel('Feature 2'); plt.legend()
plt.show()


# ===== Part B: Verify Part A using scikit-learn =====
km = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=42)
km.fit(X)
print('sklearn centroids:\n', km.cluster_centers_.round(3))
print('sklearn inertia :', round(km.inertia_, 3))
print('Scratch inertia :', round(inertia, 3))
print('Agreement between scratch and sklearn clusters (ARI):', round(adjusted_rand_score(labels, km.labels_), 4))
print('Agreement with the true groups (ARI):', round(adjusted_rand_score(y_true, km.labels_), 4))


# ===== C.1 Load and scale the data =====
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
print('Shape:', df.shape)
print(df.head())
X_iris = StandardScaler().fit_transform(df)


# ===== C.2 Elbow method and Silhouette score =====
k_values = range(1, 11)
inertias = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_iris).inertia_ for k in k_values]

sil_k = range(2, 11)
sil_scores = [silhouette_score(X_iris, KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X_iris))
              for k in sil_k]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(k_values, inertias, 'o-')
axes[0].set_title('Elbow method'); axes[0].set_xlabel('Number of clusters k'); axes[0].set_ylabel('Inertia (WCSS)')
axes[1].plot(sil_k, sil_scores, 's-', color='tab:orange')
axes[1].set_title('Silhouette score'); axes[1].set_xlabel('Number of clusters k'); axes[1].set_ylabel('Silhouette score')
for ax in axes: ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

print(pd.DataFrame({'k': list(sil_k), 'Inertia': [round(i, 2) for i in inertias[1:]],
                    'Silhouette': [round(s, 4) for s in sil_scores]}).to_string(index=False))


# ===== C.3 Final model with k = 3 =====
km_iris = KMeans(n_clusters=3, n_init=10, random_state=42)
clusters = km_iris.fit_predict(X_iris)
df['Cluster'] = clusters
df['Species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print('Points per cluster:', np.bincount(clusters))
print('Silhouette score (k=3):', round(silhouette_score(X_iris, clusters), 4))
print('\nCluster vs actual species:')
print(pd.crosstab(df['Cluster'], df['Species']))
print('\nAdjusted Rand Index vs species:', round(adjusted_rand_score(iris.target, clusters), 4))


# ===== C.4 Visualise the clusters (2-D view using PCA) =====
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_iris)
centres_2d = pca.transform(km_iris.cluster_centers_)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].scatter(X_2d[:, 0], X_2d[:, 1], c=clusters, cmap='viridis', s=20)
axes[0].scatter(centres_2d[:, 0], centres_2d[:, 1], c='red', marker='X', s=200, label='Centroids')
axes[0].set_title('K-Means clusters (k = 3)'); axes[0].legend()
axes[1].scatter(X_2d[:, 0], X_2d[:, 1], c=iris.target, cmap='viridis', s=20)
axes[1].set_title('Actual species (for comparison)')
for ax in axes: ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
plt.tight_layout(); plt.show()


# ===== C.5 Cluster profiles (average feature values) =====
print(df.groupby('Cluster')[iris.feature_names].mean().round(2))
sns.pairplot(df, vars=iris.feature_names, hue='Cluster', palette='viridis', plot_kws={'s': 15})
plt.show()
