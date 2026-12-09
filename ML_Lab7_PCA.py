# ML Lab – Experiment 7: Principal Component Analysis (PCA)
# Janhavi Kendre | PEC2026106 | ML Lab (24PCMEC103L)
# Paste into one Colab/Jupyter cell (or one cell per section) and run.

from IPython.display import display


# ===== Import libraries =====
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy import array, mean, std, cov, argsort
from numpy.linalg import eig
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.datasets import load_wine


# ===== Part A: PCA from scratch on a small matrix =====
# Declare the data matrix (4 samples, 2 features)
X = array([[4, 11], [8, 4], [13, 5], [7, 14]])
print('Original matrix')
print(X)


# ===== Step 1: Standardize the data =====
M = mean(X, axis=0)          # mean of each column
S = std(X, axis=0)           # standard deviation of each column
Z = (X - M) / S
print('Column means:', M)
print('Column std  :', S)
print('\nStandardized matrix')
print(Z)


# ===== Step 2: Find the covariance matrix =====
V = cov(Z.T)
print('Covariance matrix')
print(V)


# ===== Step 3: Find the eigenvalues and eigenvectors =====
values, vectors = eig(V)
values, vectors = values.real, vectors.real   # remove the +0j part
print('Eigenvalues')
print(values)
print('Eigenvectors (each column is one eigenvector)')
print(vectors)


# ===== Step 4: Rearrange (sort) eigenvalues and eigenvectors in descending order =====
order = argsort(values)[::-1]
values = values[order]
vectors = vectors[:, order]
print('Sorted eigenvalues')
print(values)
print('Sorted eigenvectors')
print(vectors)


# ===== Step 5: Choose principal components =====
explained = values / values.sum() * 100
print('Variance explained by each component (%)')
print(explained)
k = 1                        # keep the top 1 component
W = vectors[:, :k]
print('Chosen principal component(s)')
print(W)


# ===== Step 6: Project the data =====
P = Z.dot(W)
print('Projected data (2D -> 1D)')
print(P)


# ===== Part B: Verify Part A using sklearn =====
X_std = StandardScaler().fit_transform(X)
pca_small = PCA(n_components=2).fit(X_std)
print('Components:\n', pca_small.components_)
print('Explained variance ratio:\n', pca_small.explained_variance_ratio_)
print('PC1 values from sklearn:\n', pca_small.transform(X_std)[:, 0])


# ===== Part C: PCA from scratch on the Wine dataset =====
wine = load_wine()
wine_df = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target
print('Dataset shape:', wine_df.shape)
display(wine_df.head())

# Step 1: Standardize the data
scaler = StandardScaler()
wine_standardized = scaler.fit_transform(wine_df)

# Step 2: Compute the covariance matrix
cov_matrix = np.cov(wine_standardized.T)
print('Covariance matrix shape:', cov_matrix.shape)

# Step 3: Compute eigenvalues and eigenvectors
eigenvalues, eigenvectors = eigh(cov_matrix)  # eigh is used for symmetric matrices

# Step 4: Sort eigenvalues and eigenvectors in descending order
sorted_indices = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[sorted_indices]
eigenvectors = eigenvectors[:, sorted_indices]
print('Sorted eigenvalues:\n', eigenvalues.round(3))

# Step 5: Select the top k principal components
k = 2
top_k_eigenvectors = eigenvectors[:, :k]

# Step 6: Project the data
wine_pca = wine_standardized.dot(top_k_eigenvectors)
print('Projected data shape:', wine_pca.shape)

explained_variance = eigenvalues / eigenvalues.sum()
print('Explained variance of PC1 and PC2:', explained_variance[:k].round(4))
print('Total explained by 2 components:', round(explained_variance[:k].sum() * 100, 2), '%')

plt.figure(figsize=(7, 5))
scatter = plt.scatter(wine_pca[:, 0], wine_pca[:, 1], c=y, cmap='viridis', edgecolor='k', s=40)
plt.xlabel('Principal Component 1'); plt.ylabel('Principal Component 2')
plt.title('PCA from scratch on Wine dataset')
plt.legend(*scatter.legend_elements(), title='Class')
plt.show()


# ===== Part D: PCA with sklearn on the Wine dataset =====
X_wine = StandardScaler().fit_transform(wine.data)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_wine)
print('Explained variance ratio:', pca.explained_variance_ratio_.round(4))
print('Total:', round(pca.explained_variance_ratio_.sum() * 100, 2), '%')

plt.figure(figsize=(7, 5))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=wine.target, cmap='viridis', edgecolor='k', s=40)
plt.xlabel('Principal Component 1'); plt.ylabel('Principal Component 2')
plt.title('PCA with sklearn on Wine dataset')
plt.legend(*scatter.legend_elements(), title='Class')
plt.show()

full = PCA().fit(X_wine)
plt.plot(range(1, 14), np.cumsum(full.explained_variance_ratio_), 'o-')
plt.axhline(0.9, color='red', linestyle='--', label='90%')
plt.xlabel('Number of components'); plt.ylabel('Cumulative explained variance')
plt.title('Cumulative explained variance (Wine)'); plt.legend(); plt.grid(alpha=0.3)
plt.show()
print('Components needed for 90%:', int(np.argmax(np.cumsum(full.explained_variance_ratio_) >= 0.9)) + 1)
