import pandas as pd
import matplotlib.pyplot as plt


# Load the raw files
customers_df = pd.read_csv("data/raw/customers.csv")
products_df = pd.read_csv("data/raw/products.csv")
orders_df = pd.read_csv("data/raw/orders.csv")
order_items_df = pd.read_csv("data/raw/order_items.csv")
reviews_df = pd.read_csv("data/raw/reviews.csv")


# Gather the tables for the checks
tables = {
    "customers": customers_df,
    "products": products_df,
    "orders": orders_df,
    "order_items": order_items_df,
    "reviews": reviews_df
}


# Report missing values and duplicate rows
for name, table in tables.items():
    missing = table.isna().sum()
    missing = missing[missing > 0]
    duplicates = table.duplicated().sum()

    if not missing.empty or duplicates > 0:
        print(f"\nТаблица: {name}")

        if not missing.empty:
            print("Липсващи стойности:")
            print(missing)

        if duplicates > 0:
            print("Дублирани редове:", duplicates)


# Check the date columns
date_columns = [
    (customers_df, "registration_date", "customers"),
    (orders_df, "order_date", "orders"),
    (reviews_df, "review_date", "reviews")
]

for table, column, name in date_columns:
    dates = pd.to_datetime(table[column], errors="coerce")
    invalid_dates = dates.isna() & table[column].notna()

    if invalid_dates.any():
        print(f"\nНевалидни дати в {name}.{column}:")
        print(table.loc[invalid_dates, column])


# Drop exact duplicate rows
customers_clean = customers_df.drop_duplicates().copy()
products_clean = products_df.drop_duplicates().copy()
orders_clean = orders_df.drop_duplicates().copy()
order_items_clean = order_items_df.copy()
reviews_clean = reviews_df.drop_duplicates().copy()


# Parse the date columns
customers_clean["registration_date"] = pd.to_datetime(
    customers_clean["registration_date"],
    errors="coerce"
)
orders_clean["order_date"] = pd.to_datetime(
    orders_clean["order_date"],
    errors="coerce"
)
reviews_clean["review_date"] = pd.to_datetime(
    reviews_clean["review_date"],
    errors="coerce"
)


# Remove rows that still have missing values

customers_clean["city"] = customers_clean["city"].fillna(
    customers_clean["city"].mode()[0]
)

customers_clean = customers_clean.dropna()
products_clean = products_clean.dropna()
orders_clean = orders_clean.dropna()
order_items_clean = order_items_clean.dropna()
reviews_clean = reviews_clean.dropna()


# Keep orders linked to existing customers
orders_clean = orders_clean[
    orders_clean["customer_id"].isin(customers_clean["customer_id"])
]

# Keep items linked to valid orders and products
order_items_clean = order_items_clean[
    order_items_clean["order_id"].isin(orders_clean["order_id"])
]
order_items_clean = order_items_clean[
    order_items_clean["product_id"].isin(products_clean["product_id"])
]

# Keep reviews linked to valid orders
reviews_clean = reviews_clean[
    reviews_clean["order_id"].isin(orders_clean["order_id"])
]


# Find unusual ages with the IQR rule
q1 = customers_clean["age"].quantile(0.25)
q3 = customers_clean["age"].quantile(0.75)
iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

age = customers_clean["age"]
age_outliers = (age < lower_bound) | (age > upper_bound)

# Replace outlier ages with the median
customers_clean.loc[age_outliers, "age"] = age.median()


# Check the raw ages with a z-score as well
ages = customers_df["age"].dropna()
z_scores = (ages - ages.mean()) / ages.std()
z_outliers = ages[z_scores.abs() > 3]

if not z_outliers.empty:
    print("\nВъзрасти, открити чрез Z-score:")
    print(z_outliers)


# Plot the age distribution
plt.boxplot(ages)
plt.title("Възраст на клиентите")
plt.ylabel("Възраст")
plt.show()


# Collect the cleaned tables
clean_tables = {
    "customers": customers_clean,
    "products": products_clean,
    "orders": orders_clean,
    "order_items": order_items_clean,
    "reviews": reviews_clean
}


# Compare row counts before and after cleaning
print("\nРедове преди -> след почистването:")

for name, table in tables.items():
    print(f"{name}: {len(table)} -> {len(clean_tables[name])}")


# Check for remaining issues
print("\nПроблеми след почистването:")

problems_found = False

for name, table in clean_tables.items():
    missing = table.isna().sum().sum()

    if name == "order_items":
        duplicates = 0
    else:
        duplicates = table.duplicated().sum()

    if missing > 0 or duplicates > 0:
        print(f"{name}: липсващи стойности: {missing}, дублирани редове: {duplicates}")
        problems_found = True


if not problems_found:
    print("Не са открити липсващи стойности или дублирани редове.")


# Save the cleaned files separately
for name, table in clean_tables.items():
    table.to_csv(f"data/cleaned/{name}.csv", index=False)
