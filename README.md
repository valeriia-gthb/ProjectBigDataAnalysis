# Big Data Course Project

## Project overview

This project analyzes sales, customer behavior, and customer reviews for an online store using generated educational data. All monetary values are in euros.

## Data

The original CSV files are stored in `data/raw`, and the cleaned files are stored in `data/cleaned`. The tables cover customers, products, orders, order items, and customer reviews.

The cleaned dataset contains 1,000 orders, 120 customers, 25 products, and 358 reviews. It covers November 2025 through October 2026. These are generated project data, not records from a real store.

## Project files and workflow

1. `data_generator.py` creates test data in `data/raw`. It reads the product catalog from `data/raw/products.csv`.
2. `data_cleaning.py` checks and cleans the data, then saves the results in `data/cleaned`.
3. `data_process.py` calculates statistics, correlations, and distributions, and displays plots.
4. `time_analysis.py` analyzes weekly sales, compares forecasting methods, and reports their errors.
5. `review_analysis.py` cleans review text, calculates word frequencies and TF-IDF scores, and plots monthly rating shares.
6. `customer_segmentation.py` groups customers with K-means and summarizes results by product category.
7. `dashboard.py` displays the interactive sales, customer, and review dashboard.
8. `business_analysis.py` prints the project's own conclusions and recommendations, followed by an optional language-model analysis.

Stages 2–8 use the cleaned CSV files. If you regenerate the data, run `data_generator.py` first and then `data_cleaning.py`.

## Setup

Install the project libraries:

```bash
pip install Faker numpy pandas matplotlib seaborn scipy scikit-learn tensorflow requests plotly streamlit
```

Run commands from the project root because the scripts use relative file paths.

## Run the project

Generate and clean the data, then run the analysis scripts:

```bash
python data_generator.py
python data_cleaning.py
python data_process.py
python time_analysis.py
python review_analysis.py
python customer_segmentation.py
```

Start the stage 7 dashboard with:

```bash
streamlit run dashboard.py
```

Run the stage 8 conclusions with:

```bash
python business_analysis.py
```

## Optional OpenRouter analysis

`business_analysis.py` always prints the calculated conclusions first. If an OpenRouter key is available, it also requests an additional analysis from the configured model. Without a key, the manual conclusions still print and the AI request is skipped.

To enable the additional analysis, put a newly generated API key as the only text in `openrouter_api_key.txt` in the project root. This file is listed in `.gitignore` and should not be committed. The model name is set in the `MODEL` variable in `business_analysis.py`.
