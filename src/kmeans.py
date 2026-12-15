from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from matplotlib import pyplot as plt

def k_means(X, cluster_selection = 'silhouette'):

    scores = []
    for k in range(2, 11):
        kmeans = KMeans(n_clusters=k, random_state=42)
        labels = kmeans.fit_predict(X)
        if cluster_selection == 'silhouette':
            silhouette_avg = silhouette_score(X, labels)
            scores.append(silhouette_avg)
        else:
            inertia = kmeans.inertia_
            scores.append(inertia)

    plt.plot(range(2, 11), scores, marker='o')
    plt.title(f'KMeans {cluster_selection} scores')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Score')