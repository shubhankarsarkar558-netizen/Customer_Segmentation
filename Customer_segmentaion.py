import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# User Input
file_name = input("Enter CSV file name (e.g.,data.csv): ")
num_clusters = int(input("Enter number of clusters: "))

# Load Dataset
df = pd.read_csv("data.csv")

print("\nDataset Preview:")
print(df.head())

# Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Select Features
X = df[['Age', 'AnnualIncome', 'SpendingScore']]

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot Elbow Method
plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.grid(True)
plt.show()

# Apply K-Means
kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Visualize Clusters
plt.figure(figsize=(8, 6))

for cluster in range(num_clusters):
    cluster_data = df[df['Cluster'] == cluster]

    plt.scatter(
        cluster_data['AnnualIncome'],
        cluster_data['SpendingScore'],
        label=f'Cluster {cluster}'
    )

plt.title('Customer Segmentation')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.legend()
plt.grid(True)
plt.show()

# Cluster Profile
print("\nCluster Profile:")
cluster_profile = df.groupby('Cluster')[
    ['Age', 'AnnualIncome', 'SpendingScore']
].mean()

print(cluster_profile)

# Customers per Cluster
print("\nCustomers in Each Cluster:")
print(df['Cluster'].value_counts())

# Save Result
output_file = "customer_segmentation_result.csv"
df.to_csv(output_file, index=False)

print(f"\nResult saved successfully as '{output_file}'")

# Segment Report
print("\n========== CUSTOMER SEGMENT REPORT ==========")

for cluster in sorted(df['Cluster'].unique()):

    segment = df[df['Cluster'] == cluster]

    avg_age = segment['Age'].mean()
    avg_income = segment['AnnualIncome'].mean()
    avg_spending = segment['SpendingScore'].mean()

    print(f"\nCluster {cluster}")
    print(f"Average Age: {avg_age:.2f}")
    print(f"Average Income: {avg_income:.2f}")
    print(f"Average Spending Score: {avg_spending:.2f}")

    if avg_spending >= 70:
        print("Insight: High-value customers. Premium offers recommended.")
    elif avg_spending >= 40:
        print("Insight: Moderate-value customers. Loyalty programs recommended.")
    else:
        print("Insight: Low-spending customers. Discounts and promotions recommended.")

print("\nProject Completed Successfully!")