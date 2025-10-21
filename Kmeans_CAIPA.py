"""
TP K-Means CAIPA Julian 
The code is made with functions to develop the K-means clustering method. 
It automatically detects whether it is a 2D or 3D case and iterates forming the clusters 
until reaching a convergence associated to a given tolerance between the distance of the new centroids 
and the current ones. 
"""

### Import of libraries without Scikit-learn ### 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

### Function section ###
## Function to request the K-clusters in console
def get_cluster_count():
    while True:
        try:
            k = int(input("Enter the number of clusters (K): "))
            if k > 0:
                return k
            else:
                print("Cluster number must be 0>K.")
        except ValueError:
            print("Error: Enter a natural number.")

## Function to assign the points to the cluster with the closest centroid.
"""
The function iterates the rows of the dataframe, calculates the distances to each centroid in the centroid list and
assigns a cluster using the shortest Euclidean distance as a criterion and generates an array containing the cluster
indices of each column in the same order as the dataframe. 
"""
def assign_clusters(data, centroids):
    clusters = []
    for i, point in data.iterrows():
        distances = [np.linalg.norm(point.values - centroid) for centroid in centroids]
        cluster = np.argmin(distances)
        clusters.append(cluster)
    return np.array(clusters)

## Function to update the centroids in each iteration.
"""
The function updates the centroids using the average of the coordinates of the points belonging to the cluster associated
to a given centroid in the centroid list. It does this in a cyclic manner until the centroid list is completed. 
"""
def update_centroids(data, clusters, K):
    new_centroids = []
    for k in range(K):
        cluster_points = data[clusters == k]
        if len(cluster_points) > 0:
            new_centroid = cluster_points.mean(axis=0)
        else:
            new_centroid = data.sample(1).values[0]
        new_centroids.append(new_centroid)
    return np.array(new_centroids)

## Function to plot the data before starting the iterations.
"""
The function is used to plot the data before the clustering process, in order to see it in a general way. 
It detects the number of dimensions of the problem (2D or 3D) and then generates the visualization figure of the data. 
"""
def plot_initial_data(data):
    dimensions = data.shape[1]
    
    if dimensions == 2:
        fig=plt.figure(figsize=(8, 6))
        fig.canvas.manager.set_window_title("Initial Data")
        sns.scatterplot(x=data.iloc[:, 0], y=data.iloc[:, 1], color="black", s=50)
        plt.title("Initial Data Distribution (2D)")
        plt.xlabel("X-axis")
        plt.ylabel("Y-axis")
        plt.show()
    
    elif dimensions == 3:
        fig = plt.figure(figsize=(10, 8))
        fig.canvas.manager.set_window_title("Initial Data")
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(data.iloc[:, 0], data.iloc[:, 1], data.iloc[:, 2], color="black", s=50)
        ax.set_title("Initial Data Distribution (3D)")
        ax.set_xlabel("X-axis")
        ax.set_ylabel("Y-axis")
        ax.set_zlabel("Z-axis")
        plt.show()
    
    else:
        raise ValueError("Data must be 2D or 3D.")
    
## Function for displaying clusters in 2D.
"""
The function is used to plot the data during the clustering process in the 2D case.
"""
def plot_clusters_2d(data, clusters, centroids, iteration, K):
    palette = sns.color_palette("bright", K) 
    fig=plt.figure(figsize=(8, 6))
    fig.canvas.manager.set_window_title(f"Iteration {iteration + 1}")
    for cluster_id in range(K):
        cluster_points = data[clusters == cluster_id]
        plt.scatter(cluster_points.iloc[:, 0], cluster_points.iloc[:, 1], 
                    color=palette[cluster_id], label=f'Cluster {cluster_id + 1}', s=30)
    plt.scatter(centroids[:, 0], centroids[:, 1], color='black', marker='x', s=100, label='Centroids')
    plt.title(f"Iteration {iteration + 1}")
    plt.xlabel("X-axis")
    plt.ylabel("Y-axis")
    plt.legend()
    plt.show()

## Function for displaying clusters in 3D.
"""
The function is used to plot the data during the clustering process in the 3D case. 
(Plots in 3D and planes for better cluster visualization)
"""
def plot_clusters_3d(data, clusters, centroids, iteration, K):
    palette = sns.color_palette("bright", K)  
    fig = plt.figure(figsize=(10, 8))
    fig.canvas.manager.set_window_title(f"Iteration {iteration + 1}")

    # 3D Plot
    ax = fig.add_subplot(221, projection='3d')
    for cluster_id in range(K):
        cluster_points = data[clusters == cluster_id]
        ax.scatter(cluster_points.iloc[:, 0], cluster_points.iloc[:, 1], cluster_points.iloc[:, 2],
                   color=palette[cluster_id], label=f'Cluster {cluster_id + 1}', s=30)
    ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2], color='black', marker='x', s=100, label='Centroids')
    ax.set_title(f"Iteration {iteration + 1}")
    ax.set_xlabel("X-Axis")
    ax.set_ylabel("Y-Axis")
    ax.set_zlabel("Z-Axis")
    ax.legend()

    # XY Plane
    ax_xy = fig.add_subplot(222)
    for cluster_id in range(K):
        cluster_points = data[clusters == cluster_id]
        ax_xy.scatter(cluster_points.iloc[:, 0], cluster_points.iloc[:, 1], color=palette[cluster_id], s=30)
    ax_xy.scatter(centroids[:, 0], centroids[:, 1], color='black', marker='x', s=100)
    ax_xy.set_title("XY Plane")
    ax_xy.set_xlabel("X-Axis")
    ax_xy.set_ylabel("Y-Axis")

    # YZ Plane
    ax_yz = fig.add_subplot(223)
    for cluster_id in range(K):
        cluster_points = data[clusters == cluster_id]
        ax_yz.scatter(cluster_points.iloc[:, 1], cluster_points.iloc[:, 2], color=palette[cluster_id], s=30)
    ax_yz.scatter(centroids[:, 1], centroids[:, 2], color='black', marker='x', s=100)
    ax_yz.set_title("YZ Plane")
    ax_yz.set_xlabel("Y-Axis")
    ax_yz.set_ylabel("Z-Axis")

    # XZ Plane
    ax_xz = fig.add_subplot(224)
    for cluster_id in range(K):
        cluster_points = data[clusters == cluster_id]
        ax_xz.scatter(cluster_points.iloc[:, 0], cluster_points.iloc[:, 2], color=palette[cluster_id], s=30)
    ax_xz.scatter(centroids[:, 0], centroids[:, 2], color='black', marker='x', s=100)
    ax_xz.set_title("XZ Plane")
    ax_xz.set_xlabel("X-Axis")
    ax_xz.set_ylabel("Z-Axis")

    plt.tight_layout()
    plt.show()

## Function for the selection of the type of display according to data (2D or 3D).
"""
The function is used to plot the data during the clustering process, identifying the dimensional case. 
"""
def plot_clusters(data, clusters, centroids, iteration, K):
    if data.shape[1] == 2:
        plot_clusters_2d(data, clusters, centroids, iteration, K)
    elif data.shape[1] == 3:
        plot_clusters_3d(data, clusters, centroids, iteration, K)
    else:
        raise ValueError("Data must be 2D or 3D.")
    

## Function for displaying clusters in 2D for the final iteration.
"""
The function is used to plot the data after the clustering process in the 2D case.
"""
def plot_clusters_2d_final(data, clusters, centroids, K):
    palette = sns.color_palette("bright", K) 
    fig=plt.figure(figsize=(8, 6))
    fig.canvas.manager.set_window_title("Final Clusters")
    for cluster_id in range(K):
        cluster_points = data[clusters == cluster_id]
        plt.scatter(cluster_points.iloc[:, 0], cluster_points.iloc[:, 1], 
                    color=palette[cluster_id], label=f'Cluster {cluster_id + 1}', s=30)
    plt.scatter(centroids[:, 0], centroids[:, 1], color='black', marker='x', s=100, label='Centroids')
    plt.title("Final Clusters")
    plt.xlabel("X-axis")
    plt.ylabel("Y-axis")
    plt.legend()
    plt.show()

## Function for displaying clusters in 3D.
"""
The function is used to plot the data after the clustering process in the 3D case. 
(Plots in 3D and planes for better cluster visualization)
"""
def plot_clusters_3d_final(data, clusters, centroids, K):
    palette = sns.color_palette("bright", K)  
    fig = plt.figure(figsize=(10, 8))
    fig.canvas.manager.set_window_title("Final Clusters")

    # 3D Plot
    ax = fig.add_subplot(221, projection='3d')
    for cluster_id in range(K):
        cluster_points = data[clusters == cluster_id]
        ax.scatter(cluster_points.iloc[:, 0], cluster_points.iloc[:, 1], cluster_points.iloc[:, 2],
                   color=palette[cluster_id], label=f'Cluster {cluster_id + 1}', s=30)
    ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2], color='black', marker='x', s=100, label='Centroids')
    ax.set_title("Final Clusters")
    ax.set_xlabel("X-Axis")
    ax.set_ylabel("Y-Axis")
    ax.set_zlabel("Z-Axis")
    ax.legend()

    # XY Plane
    ax_xy = fig.add_subplot(222)
    for cluster_id in range(K):
        cluster_points = data[clusters == cluster_id]
        ax_xy.scatter(cluster_points.iloc[:, 0], cluster_points.iloc[:, 1], color=palette[cluster_id], s=30)
    ax_xy.scatter(centroids[:, 0], centroids[:, 1], color='black', marker='x', s=100)
    ax_xy.set_title("XY Plane")
    ax_xy.set_xlabel("X-Axis")
    ax_xy.set_ylabel("Y-Axis")

    # YZ Plane
    ax_yz = fig.add_subplot(223)
    for cluster_id in range(K):
        cluster_points = data[clusters == cluster_id]
        ax_yz.scatter(cluster_points.iloc[:, 1], cluster_points.iloc[:, 2], color=palette[cluster_id], s=30)
    ax_yz.scatter(centroids[:, 1], centroids[:, 2], color='black', marker='x', s=100)
    ax_yz.set_title("YZ Plane")
    ax_yz.set_xlabel("Y-Axis")
    ax_yz.set_ylabel("Z-Axis")

    # XZ Plane
    ax_xz = fig.add_subplot(224)
    for cluster_id in range(K):
        cluster_points = data[clusters == cluster_id]
        ax_xz.scatter(cluster_points.iloc[:, 0], cluster_points.iloc[:, 2], color=palette[cluster_id], s=30)
    ax_xz.scatter(centroids[:, 0], centroids[:, 2], color='black', marker='x', s=100)
    ax_xz.set_title("XZ Plane")
    ax_xz.set_xlabel("X-Axis")
    ax_xz.set_ylabel("Z-Axis")

    plt.tight_layout()
    plt.show()

## Function for the selection of the type of display according to data (2D or 3D).
"""
The function is used to plot the data after the clustering process, identifying the dimensional case. 
"""
def plot_clusters_final(data, clusters, centroids, K):
    if data.shape[1] == 2:
        plot_clusters_2d_final(data, clusters, centroids, K)
    elif data.shape[1] == 3:
        plot_clusters_3d_final(data, clusters, centroids, K)
    else:
        raise ValueError("Data must be 2D or 3D.")
    
##################################################################################################################
 
### Main ###

# Load of the file into a dataframe.
data = pd.read_csv("DataScience/TP Clustering/clustering_0.csv")

# Dimensional checking.
dimensions = data.shape[1]
print(f"Data with {dimensions} dimensions.")

# Get the number of clusters.
K = get_cluster_count()

# Random centroid initialization.
centroids = data.sample(n=K).values
print("Initial Centroids:")
print(centroids)
    
# Iteration loop parameters.
max_iterations = 50
tolerance = 1e-4  # Convergence Tolerance.

# Print of the dataset without clustering.
plot_initial_data(data)

# Iteration loop for k-means clustering process.
"""
The loop assigns the cluster to each point, define the new clusters and repeat the process until reaches the convergence
by the tolerance given, or by reaching de maxima number of iterations. 
After, the loop gets out and is shown the final result of the clustering process.
"""
for i in range(max_iterations):
    clusters = assign_clusters(data, centroids)
    new_centroids = update_centroids(data, clusters, K)
    
    plot_clusters(data, clusters, new_centroids, i, K)
    
    if np.all(np.abs(new_centroids - centroids) < tolerance):
        print("Convergence achieved.")
        break
    
    centroids = new_centroids

plot_clusters_final(data, clusters, centroids, K)