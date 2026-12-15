from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

def elbow_method(X, max_k=15):
    """
    Perform the elbow method to determine the optimal number of clusters for KMeans.

    Parameters:
    X (array-like): The input data for clustering.
    max_k (int): The maximum number of clusters to test.

    Returns:
    None: Displays a plot of the elbow method.
    """
    results = []
    for k in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(X)
        results.append(kmeans.inertia_)

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, max_k + 1), results, marker='o')
    plt.title('Elbow Method For Optimal k')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Distortion')
    plt.xticks(range(1, max_k + 1))
    plt.grid()
    plt.show()