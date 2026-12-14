import json
import sys

import pandas as pd
import requests

from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler


# Read the API key from a local file
OPENROUTER_API_KEY_FILE = "openrouter_api_key.txt"
try:
    with open(OPENROUTER_API_KEY_FILE, "r", encoding="utf-8") as key_file:
        OPENROUTER_API_KEY = key_file.read().strip()
except FileNotFoundError:
    OPENROUTER_API_KEY = ""
MODEL = "baidu/ernie-5.5-flash-preview:free"


# Format numbers for Bulgarian output
def format_number(value):
    return f"{value:,.2f}".replace(",", " ").replace(".", ",")


# Load the data and calculate the project summaries
def load_and_analyze():
    customers_df = pd.read_csv("data/cleaned/customers.csv")
    products_df = pd.read_csv("data/cleaned/products.csv")
    orders_df = pd.read_csv("data/cleaned/orders.csv")
    order_items_df = pd.read_csv("data/cleaned/order_items.csv")
    reviews_df = pd.read_csv("data/cleaned/reviews.csv")

    orders_df["order_date"] = pd.to_datetime(orders_df["order_date"])

    order_values = (
        order_items_df
        .groupby("order_id")
        .agg(order_value=("line_total", "sum"))
        .reset_index()
    )

    total_revenue = order_items_df["line_total"].sum()
    total_cost = (
        order_items_df
        .merge(products_df[["product_id", "cost"]], on="product_id")
        .assign(total_cost=lambda table: table["quantity"] * table["cost"])
        ["total_cost"]
        .sum()
    )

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

    category_results = (
        category_sales
        .groupby("category")
        .agg(
            revenue=("line_total", "sum"),
            cost=("total_cost", "sum"),
            profit=("profit", "sum")
        )
        .round(2)
        .to_dict("index")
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

    scaled_features = MinMaxScaler().fit_transform(
        customer_features[feature_columns]
    )
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    customer_features["cluster"] = kmeans.fit_predict(scaled_features)

    segment_results = (
        customer_features
        .groupby("cluster")
        .agg(
            customers=("customer_id", "count"),
            average_orders=("purchase_frequency", "mean"),
            average_spend=("total_spend", "mean"),
            average_order_value=("average_order_value", "mean")
        )
        .round(2)
        .to_dict("index")
    )

    # Assign sentiment labels from the ratings
    def get_sentiment(rating):
        if rating <= 2:
            return "Отрицателно"
        elif rating == 3:
            return "Неутрално"
        else:
            return "Положително"

    reviews_df["sentiment"] = reviews_df["rating"].apply(get_sentiment)
    sentiment_results = (
        reviews_df["sentiment"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
        .to_dict()
    )

    sales_by_month = (
        order_items_df
        .merge(orders_df[["order_id", "order_date"]], on="order_id")
        .resample("MS", on="order_date")
        .agg(revenue=("line_total", "sum"))
        .reset_index()
    )
    monthly_results = {
        row["order_date"].strftime("%Y-%m"): round(row["revenue"], 2)
        for _, row in sales_by_month.iterrows()
    }

    stats = {
        "record_counts": {
            "customers": int(customers_df["customer_id"].nunique()),
            "products": int(products_df["product_id"].nunique()),
            "orders": int(orders_df["order_id"].nunique()),
            "reviews": int(len(reviews_df))
        },
        "overall_sales": {
            "total_revenue": round(float(total_revenue), 2),
            "total_cost": round(float(total_cost), 2),
            "gross_profit": round(float(total_revenue - total_cost), 2),
            "average_order_value": round(
                float(total_revenue / len(order_values)), 2
            )
        },
        "revenue_cost_profit_by_category": category_results,
        "customer_segments": segment_results,
        "review_sentiment_percent": sentiment_results,
        "monthly_revenue": monthly_results,
        "definitions_and_limitations": [
            "Данните са генерирани за учебния проект.",
            "Приходите включват всички статуси на поръчките.",
            "Печалбата е приходи минус себестойност на продуктите.",
            "Категориите за мненията са определени по оценката.",
            "Номерата на клъстерите са етикети на K-means."
        ]
    }

    return stats


# Print conclusions based on the calculated results
def print_manual_conclusions(stats):
    overall_sales = stats["overall_sales"]
    category_results = stats["revenue_cost_profit_by_category"]
    customer_segments = stats["customer_segments"]
    monthly_revenue = stats["monthly_revenue"]
    review_sentiment = stats["review_sentiment_percent"]

    print("8. ИЗВОДИ И ПРЕПОРЪКИ")

    # Review total sales and profit by category
    print("\n1. Продажби и печалба по категории")
    print(
        f"Общите приходи са {format_number(overall_sales['total_revenue'])} €, "
        f"а брутната печалба е {format_number(overall_sales['gross_profit'])} € "
        "(приходи минус себестойност на продуктите)."
    )

    sorted_categories = sorted(
        category_results.items(),
        key=lambda item: item[1]["profit"],
        reverse=True
    )
    top_categories = sorted_categories[:3]
    lowest_category = sorted_categories[-1]

    print("Категории с най-висока изчислена печалба:")
    for category, values in top_categories:
        print(f"{category}: {format_number(values['profit'])} €")

    print(
        f"Най-ниска изчислена печалба има категория {lowest_category[0]}: "
        f"{format_number(lowest_category[1]['profit'])} €."
    )
    print(
        "Препоръка: следете резултатите на трите водещи категории и "
        "приходите и себестойността при категорията с най-ниска печалба."
    )
    print("Основа: графиката „Приходи, себестойност и печалба по категории“.")

    # Compare customer segment profiles
    print("\n2. Клиентски сегменти")
    sorted_segments = sorted(
        customer_segments.items(),
        key=lambda item: item[1]["average_spend"],
        reverse=True
    )

    for cluster, values in sorted_segments:
        print(
            f"Клъстер {cluster}: {values['customers']} клиенти, "
            f"средно {format_number(values['average_orders'])} поръчки, "
            f"{format_number(values['average_spend'])} € среден общ разход "
            "на клиент и "
            f"{format_number(values['average_order_value'])} € средна "
            "стойност на поръчка."
        )

    active_segment = max(
        customer_segments.items(),
        key=lambda item: item[1]["average_orders"]
    )
    less_active_segment = min(
        customer_segments.items(),
        key=lambda item: item[1]["average_orders"]
    )

    print(
        f"Препоръка: да се запазят активните клиенти в клъстер "
        f"{active_segment[0]}, а при клъстер {less_active_segment[0]} "
        "да се насърчават повторните поръчки. Номерата на клъстерите са етикети."
    )
    print("Основа: таблицата „Профил на клиентските клъстери“.")

    # Find the largest month-to-month drops
    print("\n3. Промени в продажбите по месеци")
    monthly_values = list(monthly_revenue.items())
    monthly_changes = []

    for index in range(1, len(monthly_values)):
        previous_month, previous_revenue = monthly_values[index - 1]
        current_month, current_revenue = monthly_values[index]
        change_percent = (
            (current_revenue - previous_revenue) / previous_revenue * 100
        )
        monthly_changes.append((current_month, change_percent))

    largest_drops = sorted(
        [change for change in monthly_changes if change[1] < 0],
        key=lambda change: change[1]
    )[:3]
    lowest_month = min(monthly_revenue.items(), key=lambda item: item[1])

    print("Най-големи спадове спрямо предходния месец:")
    for month, change_percent in largest_drops:
        print(f"{month}: {format_number(change_percent)}%")

    print(
        f"Най-нисък месечен приход има през {lowest_month[0]}: "
        f"{format_number(lowest_month[1])} €."
    )
    print(
        "Препоръка: да се проследят месеците със спад и да се оцени "
        "резултатът от тестова кампания в този период. Данните за една "
        "година не доказват повтаряща се сезонност."
    )
    print("Основа: графиката „Седмични продажби“ и месечните изчисления.")

    # Summarize the review ratings
    print("\n4. Клиентски мнения")
    print(
        f"Положителни оценки: {format_number(review_sentiment['Положително'])}%; "
        f"неутрални: {format_number(review_sentiment['Неутрално'])}%; "
        f"отрицателни: {format_number(review_sentiment['Отрицателно'])}%."
    )
    print(
        "Извод: положителните оценки са най-големият дял, но отрицателните "
        "също заслужават внимание. Прегледът на текстовете може да помогне "
        "за търсене на причините за тях."
    )
    print(
        "Ограничение: категориите за мненията са определени по оценката, "
        "а не чрез анализ на текста. Данните са генерирани за учебния проект, "
        "а приходите включват всички статуси на поръчките."
    )
    print("Основа: графиката „Sentiment на мненията по месеци“ и процентите на оценките.")


# Send the project summaries to the model through OpenRouter
def ask_llm_for_business_analysis(stats_dict):
    stats_json = json.dumps(stats_dict, indent=2, ensure_ascii=False)

    system_prompt = (
        "Ти си бизнес анализатор. Направи кратък анализ на български език "
        "само въз основа на предоставените изчислени показатели. "
        "Сумите са в евро. gross_profit е приход минус себестойност на "
        "продуктите, а не чиста печалба. В customer_segments average_spend "
        "е средният общ разход на един клиент в сегмента, а "
        "average_order_value е средната стойност на една поръчка; не ги "
        "смесвай. review_sentiment_percent е определен по оценките, а не "
        "чрез анализ на текста на отзивите; описвай го като дял на оценките. "
        "Данните са генерирани за учебен проект и не доказват тенденции на "
        "реалния пазар. Не твърди, че приходите са стабилни, растат или са "
        "сезонни, освен ако предоставените показатели го доказват. "
        "Отговори с най-много 3 изречения общо и без заглавия: в първото "
        "обобщи основните наблюдения, във второто посочи най-важното "
        "ограничение, а в третото дай една конкретна препоръка, подкрепена "
        "от показателите. Не измисляй числа или причини. Когато данните не "
        "подкрепят даден извод, посочи това ясно."
    )

    user_prompt = (
        "Ето обобщените резултати от проекта за онлайн магазин:\n\n"
        f"{stats_json}\n\n"
        "Направи бизнес анализ и препоръки."
    )

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://localhost",
        "X-OpenRouter-Title": "Big Data Student Project"
    }

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.3,
        "max_tokens": 3000
    }

    result = {}

    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=60
        )
        response.raise_for_status()
        result = response.json()
        choice = result["choices"][0]
        return choice.get("message", {}).get("content")

    except requests.exceptions.RequestException as error:
        response_text = error.response.text if error.response is not None else "N/A"
        return f"Грешка при връзка с OpenRouter: {error}\nОтговор: {response_text}"
    except (KeyError, IndexError, TypeError) as error:
        return f"Неочакван формат на отговора от API: {error}\nОтговор: {result}"


# Run the stage 8 analysis
def main():
    try:
        stats = load_and_analyze()
    except FileNotFoundError as error:
        print(f"Грешка: не е намерен необходим CSV файл: {error}")
        sys.exit(1)

    print_manual_conclusions(stats)

    if OPENROUTER_API_KEY:
        print("\nДопълнителен анализ от AI:")
        print(ask_llm_for_business_analysis(stats))
    else:
        print(
            "\nДопълнителният анализ от AI е пропуснат. "
            "Добавете нов API ключ в openrouter_api_key.txt, "
            "за да го използвате."
        )


if __name__ == "__main__":
    main()



