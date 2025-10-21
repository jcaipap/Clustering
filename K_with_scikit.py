from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
import pandas as pd

df = pd.read_csv('DataScience\TP Clustering\clustering_0.csv')

N = 4
kmeans = KMeans(n_clusters=N)
kmeans.fit(df)

plt.scatter(df['x'], df['y'], c=kmeans.labels_, alpha=0.5)

centroids = kmeans.cluster_centers_
plt.scatter(centroids[:, 0], centroids[:, 1], c=range(N), edgecolors='black', s=100)

plt.show()
