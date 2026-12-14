
import numpy as np
import pandas as pd
from faker import Faker


SEED = 42
ORDER_COUNT = 1_000
CUSTOMER_COUNT = 120
REVIEW_COUNT = 360

START_DATE = "2025-11-01"
END_DATE = "2026-10-31"

OUTPUT_DIR = "data/raw"


def generate_data():

    fake = Faker("bg_BG")
    fake.seed_instance(SEED)
    rng = np.random.default_rng(SEED)

    # Load the product catalog
    products_df = pd.read_csv(f"{OUTPUT_DIR}/products.csv")

    # Create customers
    customers = []

    for customer_id in range(1, CUSTOMER_COUNT + 1):
        customers.append({
            "customer_id": customer_id,
            "name": fake.name(),
            "age": rng.integers(18, 71),
            "city": fake.city(),
            "registration_date": fake.date_between(
                start_date=pd.Timestamp(START_DATE) - pd.Timedelta(days=365),
                end_date=pd.Timestamp(START_DATE)
            ).isoformat(),
            "customer_category": rng.choice(["Нов", "Редовен", "VIP"])
        })

    customers_df = pd.DataFrame(customers)

    # Create orders
    orders_df = pd.DataFrame({
        "order_id": range(1, ORDER_COUNT + 1),
        "customer_id": rng.integers(1, CUSTOMER_COUNT + 1, size=ORDER_COUNT),
        "order_date": rng.choice(
            pd.date_range(START_DATE, END_DATE),
            size=ORDER_COUNT
        ),
        "status": rng.choice(
            ["Обработва се", "Изпратена", "Доставена", "Доставена","Доставена","Доставена", "Отказана"],
            size=ORDER_COUNT
        ),
        "payment_method": rng.choice(
            ["Карта", "Наложен платеж", "Банков превод"],
            size=ORDER_COUNT
        )
    })

    # Create order items
    order_items = []

    for order_id in orders_df["order_id"]:
        item_count = int(rng.integers(1, 101))

        for _ in range(item_count):
            product = products_df.iloc[
                int(rng.integers(0, len(products_df)))
            ]

            order_items.append({
                "order_id": order_id,
                "product_id": product["product_id"],
                "quantity": 1,
                "unit_price": product["price"],
                "line_total": product["price"]
            })

    order_items_df = pd.DataFrame(order_items)

    # Sample review text and ratings
    review_options = [
        (1, "Very poor quality. I am disappointed."),
        (2, "I would not recommend this product."),
        (3, "The quality is acceptable."),
        (3, "It is an average product for the price."),
        (4, "I like it and would buy it again."),
        (4, "Good quality and I am satisfied."),
        (5, "Excellent product and fast delivery!"),
        (5, "Highly recommended. It works perfectly.")
    ]

    # Select orders to review
    review_orders = orders_df.sample(
        n=REVIEW_COUNT,
        random_state=SEED
    )

    reviews = []

    for _, order in review_orders.iterrows():
        rating, review_text = review_options[
            int(rng.integers(0, len(review_options)))
        ]

        reviews.append({
            "order_id": int(order["order_id"]),
            "review_date": order["order_date"],
            "review_text": review_text,
            "rating": rating
        })

    reviews_df = pd.DataFrame(reviews)

    # Add a few data issues for the cleaning step
    customers_df.loc[0, "city"] = None
    customers_df.loc[1, "age"] = 150
    customers_df.loc[len(customers_df)] = customers_df.iloc[2]

    reviews_df.loc[0, "review_text"] = None
    reviews_df["review_date"] = reviews_df["review_date"].astype(str)
    reviews_df.loc[1, "review_date"] = "not-a-date"

    return {
        "customers": customers_df,
        "orders": orders_df,
        "order_items": order_items_df,
        "reviews": reviews_df
    }


if __name__ == "__main__":
    tables = generate_data()

    for name, table in tables.items():
        table.to_csv(
            f"{OUTPUT_DIR}/{name}.csv",
            index=False,
        )
