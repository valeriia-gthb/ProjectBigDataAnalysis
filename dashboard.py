import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler


st.title("Табло за анализ на онлайн магазин")


# Load the cleaned data
customers_df = pd.read_csv("data/cleaned/customers.csv")
orders_df = pd.read_csv("data/cleaned/orders.csv")
order_items_df = pd.read_csv("data/cleaned/order_items.csv")
products_df = pd.read_csv("data/cleaned/products.csv")
reviews_df = pd.read_csv("data/cleaned/reviews.csv")

orders_df["order_date"] = pd.to_datetime(orders_df["order_date"])
reviews_df["review_date"] = pd.to_datetime(reviews_df["review_date"])


# Join orders with product categories and costs
sales_df = order_items_df.merge(
    orders_df[["order_id", "customer_id", "order_date"]],
    on="order_id"
)

sales_df = sales_df.merge(
    products_df[["product_id", "category", "cost"]],
    on="product_id"
)

sales_df["total_cost"] = sales_df["quantity"] * sales_df["cost"]
sales_df["profit"] = sales_df["line_total"] - sales_df["total_cost"]


# Prepare the customer features used in stage 6
order_values = (
    order_items_df
    .groupby("order_id")
    .agg(order_value=("line_total", "sum"))
    .reset_index()
)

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

customer_features = customers_df[["customer_id"]].merge(
    customer_features,
    on="customer_id",
    how="left"
)

feature_columns = [
    "purchase_frequency",
    "total_spend",
    "average_order_value"
]
customer_features[feature_columns] = customer_features[feature_columns].fillna(0)

scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(customer_features[feature_columns])

# Use the two-cluster solution selected in stage 6
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
customer_features["cluster"] = kmeans.fit_predict(scaled_features)


# Assign sentiment labels from the ratings
def get_sentiment(rating):
    if rating <= 2:
        return "Отрицателно"
    elif rating == 3:
        return "Неутрално"
    else:
        return "Положително"


reviews_df["sentiment"] = reviews_df["rating"].apply(get_sentiment)


# Set the dashboard date and category filters
min_date = sales_df["order_date"].min().date()
max_date = sales_df["order_date"].max().date()

selected_dates = st.sidebar.date_input(
    "Период",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

start_date = pd.Timestamp(selected_dates[0])
end_date = pd.Timestamp(selected_dates[-1]) + pd.Timedelta(days=1)

category_options = ["Всички"] + sorted(sales_df["category"].unique())
selected_category = st.sidebar.selectbox("Категория продукт", category_options)

filtered_sales = sales_df[
    (sales_df["order_date"] >= start_date)
    & (sales_df["order_date"] < end_date)
]

if selected_category != "Всички":
    filtered_sales = filtered_sales[
        filtered_sales["category"] == selected_category
    ]

if filtered_sales.empty:
    st.warning("Няма продажби за избрания период и категория.")
    st.stop()


# Show the sales KPIs
total_revenue = filtered_sales["line_total"].sum()
total_profit = filtered_sales["profit"].sum()
order_count = filtered_sales["order_id"].nunique()
customer_count = filtered_sales["customer_id"].nunique()
average_order_value = total_revenue / order_count

monthly_revenue = (
    filtered_sales
    .resample("MS", on="order_date")["line_total"]
    .sum()
)

if len(monthly_revenue) >= 2 and monthly_revenue.iloc[-2] != 0:
    revenue_growth = (
        (monthly_revenue.iloc[-1] - monthly_revenue.iloc[-2])
        / monthly_revenue.iloc[-2]
        * 100
    )
    growth_value = f"{revenue_growth:.1f}%"
else:
    growth_value = "Няма достатъчно данни"

st.header("Продажби")
kpi_columns = st.columns(3)
kpi_columns[0].metric("Общи приходи", f"{total_revenue:,.2f}")
kpi_columns[1].metric("Обща печалба", f"{total_profit:,.2f}")
kpi_columns[2].metric("Ръст спрямо предходния месец", growth_value)

kpi_columns = st.columns(3)
kpi_columns[0].metric("Брой поръчки", order_count)
kpi_columns[1].metric("Брой клиенти", customer_count)
kpi_columns[2].metric("Средна стойност на поръчка", f"{average_order_value:,.2f}")


# Plot actual and forecast weekly sales
weekly_sales = (
    filtered_sales
    .resample("W-SUN", on="order_date")
    .agg(sales=("line_total", "sum"))
    .reset_index()
    .rename(columns={"order_date": "week_end"})
)

actual_sales = weekly_sales[["week_end", "sales"]].copy()
actual_sales["type"] = "Реални продажби"

future_weeks = pd.date_range(
    start=weekly_sales["week_end"].max() + pd.Timedelta(days=7),
    periods=4,
    freq="W-SUN"
)

forecast_sales = pd.DataFrame({
    "week_end": future_weeks,
    "sales": [weekly_sales["sales"].tail(4).mean()] * 4,
    "type": "Прогноза"
})

sales_chart = pd.concat([actual_sales, forecast_sales], ignore_index=True)
sales_figure = px.line(
    sales_chart,
    x="week_end",
    y="sales",
    color="type",
    title="Реални и прогнозирани седмични продажби"
)
st.plotly_chart(sales_figure, use_container_width=True)


# Compare revenue, cost and profit by category
category_summary = (
    filtered_sales
    .groupby("category")
    .agg(
        revenue=("line_total", "sum"),
        cost=("total_cost", "sum"),
        profit=("profit", "sum")
    )
    .reset_index()
)

category_chart = category_summary.melt(
    id_vars="category",
    var_name="Показател",
    value_name="Стойност"
)

category_figure = px.bar(
    category_chart,
    x="category",
    y="Стойност",
    color="Показател",
    barmode="group",
    title="Приходи, себестойност и печалба по категории"
)
st.plotly_chart(category_figure, use_container_width=True)


# Show the number of customers in each cluster
st.header("Клиенти")
cluster_counts = (
    customer_features
    .groupby("cluster")
    .size()
    .reset_index(name="customers")
)
cluster_counts["cluster"] = "Клъстер " + cluster_counts["cluster"].astype(str)

cluster_figure = px.bar(
    cluster_counts,
    x="cluster",
    y="customers",
    title="Брой клиенти по сегменти"
)
st.plotly_chart(cluster_figure, use_container_width=True)


# Plot monthly sentiment shares
st.header("Клиентски мнения")
st.caption("Филтърът по категория се отнася до продажбите, не до мненията.")

filtered_reviews = reviews_df[
    (reviews_df["review_date"] >= start_date)
    & (reviews_df["review_date"] < end_date)
]

if filtered_reviews.empty:
    st.info("Няма мнения за избрания период.")
else:
    filtered_reviews = filtered_reviews.copy()
    filtered_reviews["month"] = (
        filtered_reviews["review_date"].dt.to_period("M").astype(str)
    )

    sentiment_counts = (
        filtered_reviews
        .groupby(["month", "sentiment"])
        .size()
        .unstack(fill_value=0)
    )

    sentiment_percent = (
        sentiment_counts
        .div(sentiment_counts.sum(axis=1), axis=0)
        * 100
    )

    sentiment_chart = sentiment_percent.reset_index().melt(
        id_vars="month",
        var_name="Sentiment",
        value_name="Дял (%)"
    )

    sentiment_figure = px.bar(
        sentiment_chart,
        x="month",
        y="Дял (%)",
        color="Sentiment",
        barmode="stack",
        title="Дял на мненията по месеци"
    )
    st.plotly_chart(sentiment_figure, use_container_width=True)
