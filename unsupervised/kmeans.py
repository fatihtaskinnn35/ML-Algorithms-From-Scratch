import numpy as np


class KMeans:
    def __init__(self, k=3, n_iterations=100):
        self.k = k
        self.n_iterations = n_iterations
        self.centroids = None

    def fit(self, X):
        random_idx = np.random.choice(len(X), self.k, replace=False)
        self.centroids = X[random_idx]

        for _ in range(self.n_iterations):
            labels = self._assign_clusters(X)
            new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(self.k)])
            if np.allclose(self.centroids, new_centroids):
                break
            self.centroids = new_centroids

    def predict(self, X):
        return self._assign_clusters(X)

    def _assign_clusters(self, X):
        distances = np.array([np.sqrt(np.sum((X - c) ** 2, axis=1)) for c in self.centroids])
        return np.argmin(distances, axis=0)


if __name__ == "__main__":
    from sklearn.datasets import make_blobs
    import matplotlib.pyplot as plt

    X, _ = make_blobs(n_samples=300, centers=3, random_state=42)

    model = KMeans(k=3)
    model.fit(X)
    labels = model.predict(X)

    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
    plt.scatter(model.centroids[:, 0], model.centroids[:, 1], c="red", marker="X", s=200)
    plt.title("KMeans Clustering")
    plt.show()
