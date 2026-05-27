import numpy as np


class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.components = None
        self.mean = None

    def fit(self, X):
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean
        cov_matrix = np.cov(X_centered.T)
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
        sorted_idx = np.argsort(eigenvalues)[::-1]
        self.components = eigenvectors[:, sorted_idx[:self.n_components]].T

    def transform(self, X):
        return np.dot(X - self.mean, self.components.T)


if __name__ == "__main__":
    from sklearn.datasets import load_iris
    import matplotlib.pyplot as plt

    data = load_iris()
    X, y = data.data, data.target

    model = PCA(n_components=2)
    model.fit(X)
    X_reduced = model.transform(X)

    plt.scatter(X_reduced[:, 0], X_reduced[:, 1], c=y, cmap="viridis")
    plt.title("PCA - Iris Dataset (2D)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.show()
