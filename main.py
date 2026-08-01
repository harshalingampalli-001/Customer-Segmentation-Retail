import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# =====================================
# STEP 1 : Load Dataset
# =====================================
df = pd.read_excel("data/online_retail.xlsx")

# =====================================
# STEP 2 : Data Cleaning
# =====================================
df = df.dropna(subset=["CustomerID"])
df = df[df["Quantity"] > 0]
df = df[df["UnitPrice"] > 0]

# =====================================
# STEP 3 : Feature Engineering
# =====================================
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

# =====================================
# STEP 4 : Customer Dataset
# =====================================
customer_df = df.groupby("CustomerID").agg({
    "TotalPrice": "sum",
    "Quantity": "sum",
    "InvoiceNo": "nunique"
})

customer_df.columns = [
    "TotalSpending",
    "TotalQuantity",
    "TotalOrders"
]

customer_df = customer_df.reset_index()

# =====================================
# Histogram of Customer Spending
# =====================================

plt.figure(figsize=(8,5))

plt.hist(customer_df["TotalSpending"], bins=30)

plt.title("Distribution of Customer Spending")
plt.xlabel("Total Spending (£)")
plt.ylabel("Number of Customers")

plt.savefig("images/customer_spending_histogram.png")
plt.close()

# =====================================
# STEP 5 : Feature Scaling
# =====================================
features = customer_df[
    ["TotalSpending", "TotalQuantity", "TotalOrders"]
]

scaler = StandardScaler()

scaled_features = scaler.fit_transform(features)

# =====================================
# Elbow Method
# =====================================

wcss = []

for k in range(1, 11):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    model.fit(scaled_features)
    wcss.append(model.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.savefig("images/elbow_method.png")
plt.show()

# =====================================
# STEP 6 : Train K-Means
# =====================================

from sklearn.cluster import KMeans

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

customer_df["Cluster"] = kmeans.fit_predict(scaled_features)

print("=" * 60)
print("FIRST 10 CUSTOMERS WITH CLUSTERS")
print("=" * 60)

print(customer_df.head(10))

print("\n")

print("=" * 60)
print("CUSTOMERS IN EACH CLUSTER")
print("=" * 60)

print(customer_df["Cluster"].value_counts().sort_index())
print("\n")

print("=" * 70)
print("CLUSTER SUMMARY")
print("=" * 70)

cluster_summary = customer_df.groupby("Cluster").agg({
    "TotalSpending": "mean",
    "TotalQuantity": "mean",
    "TotalOrders": "mean",
    "CustomerID": "count"
})

cluster_summary.rename(columns={
    "CustomerID": "NumberOfCustomers"
}, inplace=True)

print(cluster_summary)
# =====================================
# STEP 7 : PCA Visualization
# =====================================

pca = PCA(n_components=2)

pca_features = pca.fit_transform(scaled_features)

customer_df["PCA1"] = pca_features[:, 0]
customer_df["PCA2"] = pca_features[:, 1]

plt.figure(figsize=(10, 7))

plt.scatter(
    customer_df["PCA1"],
    customer_df["PCA2"],
    c=customer_df["Cluster"],
    cmap="viridis"
)

plt.title("Customer Segmentation using K-Means")

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.colorbar(label="Cluster")

plt.savefig("images/customer_clusters.png")
plt.close()
# =====================================
# =====================================
# STEP 8 : Save Results
# =====================================

customer_df.to_csv(
    "reports/customer_segments.csv",
    index=False
)

print("\nResults saved successfully!")