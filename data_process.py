import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm, uniform, binom


customers_df = pd.read_csv("data/cleaned/customers.csv")
products_df = pd.read_csv("data/cleaned/products.csv")
order_items_df = pd.read_csv("data/cleaned/order_items.csv")
reviews_df = pd.read_csv("data/cleaned/reviews.csv")
orders_df = pd.read_csv("data/cleaned/orders.csv")

# Encode product categories for the analysis
product_features = products_df[["category", "price", "cost"]].copy()

product_features = pd.get_dummies(
    product_features,
    columns=["category"],
    dtype=int
)

print(product_features.head().to_string())


# Order-level analysis
# Calculate values for each order
order_summary = (
    order_items_df
    .groupby("order_id")[["quantity", "line_total"]]
    .sum()
    .reset_index()
)

order_summary = order_summary.rename(columns={
    "quantity": "total_quantity",
    "line_total": "order_value"
})


# Summarize product prices and costs
product_stats = products_df[["price", "cost"]]

print("\nСтатистика за цената и себестойността:")
print(product_stats.describe())
print("Мода:")
print(product_stats.mode())
print("Дисперсия:")
print(product_stats.var())


# Summarize order quantities and values
order_stats = order_summary[["total_quantity", "order_value"]]

print("\nСтатистика за количеството и стойността на поръчките:")
print(order_stats.describe())
print("Мода:")
print(order_stats.mode())
print("Дисперсия:")
print(order_stats.var())






# Plot the distributions of prices, quantities and order values

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.hist(products_df["price"])
plt.title("Разпределение на цените")
plt.xlabel("Цена в евро")
plt.ylabel("Брой продукти")

plt.subplot(1, 3, 2)
plt.hist(order_summary["total_quantity"])
plt.title("Количество в поръчките")
plt.xlabel("Брой продукти")
plt.ylabel("Брой поръчки")

plt.subplot(1, 3, 3)
plt.hist(order_summary["order_value"])
plt.title("Стойност на поръчките")
plt.xlabel("Стойност в евро")
plt.ylabel("Брой поръчки")

plt.show()





# Compare order values with normal and uniform distributions
order_values = order_summary["order_value"]
x_values = np.linspace(order_values.min(), order_values.max(), 100)
plt.figure(figsize=(8, 5))
plt.hist(order_values, density=True, alpha=0.5, label="Поръчки")
plt.plot(
    x_values,
    norm.pdf(x_values, order_values.mean(), order_values.std()),
    label="Нормално разпределение"
)
plt.plot(
    x_values,
    uniform.pdf(
        x_values,
        loc=order_values.min(),
        scale=order_values.max() - order_values.min()
    ),
    label="Равномерно разпределение"
)
plt.title("Нормално и равномерно разпределение")
plt.xlabel("Стойност на поръчката")
plt.ylabel("Плътност")
plt.legend()
plt.show()


# Plot the binomial distribution for delivered orders
order_count = len(orders_df)
delivery_probability = (orders_df["status"] == "Доставена").mean()
delivered_counts = np.arange(order_count + 1)

delivery_distribution = binom.pmf(
    delivered_counts,
    order_count,
    delivery_probability
)
plt.figure(figsize=(8, 5))
plt.plot(delivered_counts, delivery_distribution)
plt.title("Биномиално разпределение на доставените поръчки")
plt.xlabel("Брой доставени поръчки")
plt.ylabel("Вероятност")
plt.show()





# Check Pearson and Spearman correlations for orders
order_features = order_summary[["total_quantity", "order_value"]]

print("\nКорелация на Pearson за поръчките:")
correlation = order_features.corr(method="pearson")
print(correlation)

print("\nКорелация на Spearman за поръчките:")
print(order_features.corr(method="spearman"))


# Compare product prices and costs
product_features_for_correlation = products_df[["price", "cost"]]

print("\nКорелация на Pearson за продуктите:")
print(product_features_for_correlation.corr(method="pearson"))

print("\nКорелация на Spearman за продуктите:")
print(product_features_for_correlation.corr(method="spearman"))

print("\nИнтерпретация на корелациите:")
print(
    "При поръчките има много силна положителна връзка между общото количество и стойността."
+
    "\nПри продуктите има много силна положителна връзка между цената и себестойността."
+
    "\nкорелацията не доказва причинно-следствена зависимост."
)

# Plot the correlations and relationships
correlation = order_features.corr(method="pearson")

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
sns.heatmap(correlation, annot=True, vmin=-1, vmax=1)
plt.title("Корелация за поръчките")

plt.subplot(1, 3, 2)
plt.scatter(
    order_summary["total_quantity"],
    order_summary["order_value"]
)
plt.title("Количество и стойност на поръчката")
plt.xlabel("Количество продукти")
plt.ylabel("Стойност в евро")

plt.subplot(1, 3, 3)
plt.scatter(products_df["price"], products_df["cost"])
plt.title("Цена и себестойност")
plt.xlabel("Цена в евро")
plt.ylabel("Себестойност в евро")

plt.show()


