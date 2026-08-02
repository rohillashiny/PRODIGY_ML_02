# PRODIGY_ML_02 - Customer Segmentation using K-Means Clustering

## Task Objective
Create a K-means clustering algorithm to group retail store customers based on their purchase history.

## Dataset
[Customer Segmentation Tutorial](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) (Kaggle - Mall Customers dataset)

## Approach
- Loaded customer data with `Annual Income` and `Spending Score` features
- Scaled features using StandardScaler (required since K-means relies on distance calculations)
- Used the Elbow Method to determine the optimal number of clusters
- Trained a K-Means model with k=5 clusters
- Visualized clusters and their centroids
- Interpreted each cluster's real-world customer profile

## Results
Identified 5 distinct customer segments:

| Cluster | Income | Spending | Profile |
|---|---|---|---|
| 0 | Mid | Mid | Average customers |
| 1 | High | High | Target customers (most valuable) |
| 2 | Low | High | Impulsive spenders |
| 3 | High | Low | Careful high-earners (upsell potential) |
| 4 | Low | Low | Budget-conscious customers |

## Tech Stack
- Python
- pandas, numpy
- scikit-learn
- matplotlib, seaborn

## How to Run
1. Download `Mall_Customers.csv` from the dataset link above and place it in this folder
2. Install dependencies:
   ```bash
   pip3 install pandas numpy scikit-learn matplotlib seaborn
   ```
3. Run the script:
   ```bash
   python3 customer_segmentation.py
   ```

## Output Files
- `elbow_method.png` - determining optimal cluster count
- `customer_clusters.png` - visualized customer segments with centroids
- `customers_with_clusters.csv` - original data with assigned cluster labels

## Author
Shiny Rohilla
