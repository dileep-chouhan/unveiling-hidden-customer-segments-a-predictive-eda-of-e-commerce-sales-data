import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
num_customers = 200
data = {
    'CustomerID': range(1, num_customers + 1),
    'Age': np.random.randint(18, 65, num_customers),
    'AnnualIncome': np.random.randint(20000, 150000, num_customers),
    'SpendingScore': np.random.randint(1, 101, num_customers),
    'ProductCategoryA': np.random.randint(0, 10, num_customers), #Number of purchases in category A
    'ProductCategoryB': np.random.randint(0, 10, num_customers), #Number of purchases in category B
    'ProductCategoryC': np.random.randint(0, 10, num_customers)  #Number of purchases in category C
}
df = pd.DataFrame(data)
# --- 2. Data Cleaning and Feature Engineering (Minimal in this synthetic example) ---
#In a real-world scenario, this section would involve handling missing values, outliers, etc.
# --- 3. Analysis: Customer Segmentation using Hierarchical Clustering ---
# Select features for clustering
X = df[['AnnualIncome', 'SpendingScore', 'ProductCategoryA', 'ProductCategoryB', 'ProductCategoryC']]
# Perform hierarchical clustering
linked = linkage(X, 'ward')
# --- 4. Visualization: Dendrogram ---
plt.figure(figsize=(12, 7))
dendrogram(linked, orientation='top', distance_sort='descending', show_leaf_counts=True)
plt.title('Hierarchical Clustering Dendrogram')
plt.xlabel('Customer ID')
plt.ylabel('Distance')
plt.tight_layout()
# Save the dendrogram
dendrogram_filename = 'customer_segmentation_dendrogram.png'
plt.savefig(dendrogram_filename)
print(f"Dendrogram saved to {dendrogram_filename}")
# --- 5. Visualization: Customer Segmentation Plot (Scatter Plot) ---
# (Illustrative -  Requires determining optimal number of clusters from dendrogram)
# Example: Assume 3 clusters based on dendrogram interpretation
from sklearn.cluster import AgglomerativeClustering
clusterer = AgglomerativeClustering(n_clusters=3, affinity='euclidean', linkage='ward')
df['Cluster'] = clusterer.fit_predict(X)
plt.figure(figsize=(10, 6))
sns.scatterplot(x='AnnualIncome', y='SpendingScore', hue='Cluster', data=df, palette='viridis')
plt.title('Customer Segmentation based on Annual Income and Spending Score')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.tight_layout()
#Save the scatter plot
scatter_plot_filename = 'customer_segmentation_scatter.png'
plt.savefig(scatter_plot_filename)
print(f"Scatter plot saved to {scatter_plot_filename}")
print("Analysis Complete.")