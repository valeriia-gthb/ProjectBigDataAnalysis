import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


# Load customer reviews
reviews_df = pd.read_csv("data/cleaned/reviews.csv")
reviews_df["review_date"] = pd.to_datetime(reviews_df["review_date"])


# Clean and normalize the review text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^а-яa-z\s]", " ", text)
    return " ".join(text.split())


reviews_df["clean_text"] = reviews_df["review_text"].apply(clean_text)


# Count words and two-word phrases
count_vectorizer = CountVectorizer(ngram_range=(1, 2))
count_matrix = count_vectorizer.fit_transform(reviews_df["clean_text"])

word_counts = pd.DataFrame({
    "term": count_vectorizer.get_feature_names_out(),
    "count": np.asarray(count_matrix.sum(axis=0)).ravel()
})

word_counts = word_counts.sort_values("count", ascending=False)
top_words = word_counts.head(10)

print("\nНай-чести думи и фрази:")
print(top_words)


# Calculate TF-IDF scores
tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2))
tfidf_matrix = tfidf_vectorizer.fit_transform(reviews_df["clean_text"])

tfidf_scores = pd.DataFrame({
    "term": tfidf_vectorizer.get_feature_names_out(),
    "score": np.asarray(tfidf_matrix.mean(axis=0)).ravel()
})

tfidf_scores = tfidf_scores.sort_values("score", ascending=False)

print("\nНай-високи средни TF-IDF стойности:")
print(tfidf_scores.head(10))


# Plot the most frequent terms
plt.barh(top_words["term"], top_words["count"])
plt.title("Най-чести думи и фрази в мненията")
plt.xlabel("Честота")
plt.ylabel("Дума или фраза")
plt.tight_layout()
plt.show()


# Assign sentiment labels from the ratings
def get_sentiment(rating):
    if rating <= 2:
        return "Отрицателно"
    elif rating == 3:
        return "Неутрално"
    else:
        return "Положително"


reviews_df["sentiment"] = reviews_df["rating"].apply(get_sentiment)

sentiment_share = reviews_df["sentiment"].value_counts(normalize=True) * 100

print("\nДял на положителните, неутралните и отрицателните мнения (%):")
print(sentiment_share)


# Calculate monthly sentiment shares
reviews_df["month"] = reviews_df["review_date"].dt.to_period("M").astype(str)

sentiment_by_month = (
    reviews_df
    .groupby(["month", "sentiment"])
    .size()
    .unstack(fill_value=0)
)

sentiment_percent = (
    sentiment_by_month
    .div(sentiment_by_month.sum(axis=1), axis=0)
    * 100
)


# Plot sentiment shares over time
sentiment_percent.plot(kind="bar", stacked=True)
plt.title("Sentiment на мненията по месеци")
plt.xlabel("Месец")
plt.ylabel("Дял на мненията (%)")
plt.legend(title="Sentiment")
plt.show()


# Sentiment comes from ratings, not from the review text
print("\nОграничение: sentiment е определен по оценката и не отчита нюансите в текста.")


# Of 358 reviews, 194 ratings are positive, 88 neutral and 76 negative.
# Frequent terms include "product" (138) and "quality" (125).
# Reviews use a small set of repeated templates, so the word counts are limited.
# Sentiment labels come from ratings and do not capture the meaning of the text.
