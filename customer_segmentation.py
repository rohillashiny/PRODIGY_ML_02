"""
Task 2: K-Means Clustering - Customer Segmentation
Groups retail customers based on purchase history
Dataset: Kaggle Customer Segmentation Tutorial (Mall Customers)
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# 1. LOAD THE DATA
# -----------------------------
# Make sure Mall_Customers.csv is in the same folder as this script
df = pd.read_csv("Mall_Customers.csv")

print("Dataset shape:", df.shape)
print(df.head())
print("\nColumn names:", df.columns.tolist())

# -----------------------------
# 2. SELECT RELEVANT FEATURES
# -----------------------------
# We'll cluster customers based on:
# Annual Income (k$)   -> how much they earn
# Spending Score (1-100) -> how much they spend (Kaggle-assigned score)
# These two together reveal genuine purchase-behavior groups

features = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[features]

print("\nMissing values:\n", X.isnull().sum())

# -----------------------------
# 3. SCALE THE DATA
# -----------------------------
# K-means uses distance between points, so features must be on the same scale
# (income is in the thousands, spending score is 1-100 -- without scaling,
# income would unfairly dominate the distance calculation)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# 4. FIND THE OPTIMAL NUMBER OF CLUSTERS (Elbow Method)
# -----------------------------
# We don't know upfront how many customer groups exist, so we test a range
# and look for the "elbow" -- the point where adding more clusters stops
# meaningfully reducing error
inertia = []
k_range = range(1, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(k_range, inertia, marker="o")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia (within-cluster sum of squares)")
plt.title("Elbow Method for Optimal k")
plt.xticks(k_range)
plt.tight_layout()
plt.savefig("elbow_method.png")
plt.close()

print("\nElbow chart saved as elbow_method.png -- open it to see where the curve bends.")

# -----------------------------
# 5. TRAIN K-MEANS WITH CHOSEN k
# -----------------------------
# For this dataset, k=5 is the well-known optimal cluster count
# (visible as the elbow point, and confirmed by the well-documented shape
# of this specific dataset)
optimal_k = 5

kmeans = KMeans(n_clusters=optimal_k, init="k-means++", random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# -----------------------------
# 6. VISUALIZE THE CLUSTERS
# -----------------------------
plt.figure(figsize=(9, 7))
sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="Set1",
    s=80
)

# Plot cluster centers (converted back to original scale)
centers = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(centers[:, 0], centers[:, 1], c="black", marker="X", s=250, label="Centroids")

plt.title(f"Customer Segments (k={optimal_k})")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.tight_layout()
plt.savefig("customer_clusters.png")
plt.close()

print("\nCluster plot saved as customer_clusters.png")

# -----------------------------
# 7. INTERPRET THE CLUSTERS
# -----------------------------
print("\n--- Cluster Summary (average values per group) ---")
cluster_summary = df.groupby("Cluster")[features].mean()
cluster_summary["Count"] = df.groupby("Cluster").size()
print(cluster_summary)

# Human-readable labels based on typical patterns in this dataset
print("\n--- Typical interpretation ---")
print("""
Cluster patterns usually seen in this dataset:
- High income, high spending  -> Target customers (premium buyers)
- High income, low spending   -> Careful spenders (potential to upsell)
- Low income, high spending   -> Impulsive spenders
- Low income, low spending    -> Budget-conscious customers
- Mid income, mid spending    -> Average/typical customers
""")

# -----------------------------
# 8. SAVE THE SEGMENTED DATA
# -----------------------------
df.to_csv("customers_with_clusters.csv", index=False)
print("Segmented customer data saved as customers_with_clusters.csv")
