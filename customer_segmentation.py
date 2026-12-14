import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler


# Load the cleaned data
customers_df = pd.read_csv("data/cleaned/customers.csv")
orders_df = pd.read_csv("data/cleaned/orders.csv")
order_items_df = pd.read_csv("data/cleaned/order_items.csv")
products_df = pd.read_csv("data/cleaned/products.csv")


# Calculate each order value
order_values = (
    order_items_df
    .groupby("order_id")
    .agg(order_value=("line_total", "sum"))
    .reset_index()
)


# Summarize order activity by customer
customer_orders = orders_df.merge(order_values, on="order_id")

customer_features = (
    customer_orders
    .groupby("customer_id")
    .agg(
        purchase_frequency=("order_id", "nunique"),
        total_spend=("order_value", "sum"),
        average_order_value=("order_value", "mean")
    )
    .reset_index()
)

# Keep customers who have no orders
customer_features = customers_df[["customer_id"]].merge(
    customer_features,
    on="customer_id",
    how="left"
)

customer_features[
    ["purchase_frequency", "total_spend", "average_order_value"]
] = customer_features[
    ["purchase_frequency", "total_spend", "average_order_value"]
].fillna(0)


# Scale the customer features for K-means
features = customer_features[
    ["purchase_frequency", "total_spend", "average_order_value"]
]

scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(features)


# Compare silhouette scores to choose the number of clusters
cluster_options = range(2, 6)
silhouette_scores = []

for k in cluster_options:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(scaled_features)
    silhouette_scores.append(
        silhouette_score(scaled_features, cluster_labels)
    )

cluster_selection = pd.DataFrame({
    "clusters": list(cluster_options),
    "silhouette_score": silhouette_scores
})

best_k = int(
    cluster_selection.loc[
        cluster_selection["silhouette_score"].idxmax(),
        "clusters"
    ]
)

print("\nСравнение на броя клъстери:")
print(cluster_selection)
print("Избран брой клъстери:", best_k)


# Assign customers to clusters
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
customer_features["cluster"] = kmeans.fit_predict(scaled_features)

cluster_profile = (
    customer_features
    .groupby("cluster")
    .agg(
        customers=("customer_id", "count"),
        average_orders=("purchase_frequency", "mean"),
        average_spend=("total_spend", "mean"),
        average_order_value=("average_order_value", "mean")
    )
    .round(2)
)

print("\nПрофил на клиентските клъстери:")
print(cluster_profile)


# Join order items with product categories and costs
category_sales = order_items_df.merge(
    products_df[["product_id", "category", "cost"]],
    on="product_id"
)

category_sales["total_cost"] = (
    category_sales["quantity"] * category_sales["cost"]
)
category_sales["profit"] = (
    category_sales["line_total"] - category_sales["total_cost"]
)

category_analysis = (
    category_sales
    .groupby("category")
    .agg(
        revenue=("line_total", "sum"),
        cost=("total_cost", "sum"),
        profit=("profit", "sum")
    )
    .sort_values("revenue", ascending=False)
)

print("\nПриходи, себестойност и печалба по категории:")
print(category_analysis)
