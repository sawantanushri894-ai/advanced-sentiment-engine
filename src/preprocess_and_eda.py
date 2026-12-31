"""
Step 3: Text Cleaning, Preprocessing & Exploratory Data Analysis (EDA)
Project: Advanced Sentiment Engine (CODTECH Internship - Project 28)
Author: Anushri Sawant (CIS1699)
"""

import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources (runs once, skips if already downloaded)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# Configure plot styling
sns.set_theme(style="whitegrid")
CHARTS_DIR = "outputs/charts"
os.makedirs(CHARTS_DIR, exist_ok=True)

# Initialize NLP tools
STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def clean_text(text):
    """Lowercase, remove punctuation/numbers, strip stopwords, and lemmatize."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)  # Keep only letters and spaces
    tokens = text.split()
    cleaned_tokens = [
        LEMMATIZER.lemmatize(word)
        for word in tokens
        if word not in STOP_WORDS and len(word) > 2
    ]
    return " ".join(cleaned_tokens)


def run_preprocessing_and_eda(input_path="data/reviews.csv", output_path="data/cleaned_reviews.csv"):
    """Load data, clean text, print EDA summary, and save visual charts."""
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} reviews from {input_path}")
    print(f"Missing values:\n{df.isnull().sum()}\n")

    # Apply text cleaning
    df["cleaned_text"] = df["review_text"].apply(clean_text)
    df["word_count"] = df["review_text"].apply(lambda x: len(str(x).split()))

    # Save cleaned dataset for Step 4 (Modeling)
    df.to_csv(output_path, index=False)
    print(f"Cleaned dataset saved to: {output_path}")
    print(f"Average review word count: {df['word_count'].mean():.1f} words\n")

    # ---------------------------------------------------------
    # Chart 1: Sentiment Distribution
    # ---------------------------------------------------------
    plt.figure(figsize=(8, 5))
    order = ["Positive", "Neutral", "Negative"]
    palette = {"Positive": "#2ecc71", "Neutral": "#f1c40f", "Negative": "#e74c3c"}

    ax = sns.countplot(data=df, x="sentiment", order=order, hue="sentiment", palette=palette, legend=False)
    plt.title("Overall Customer Sentiment Distribution", fontsize=14, fontweight="bold")
    plt.xlabel("Sentiment", fontsize=12)
    plt.ylabel("Number of Reviews", fontsize=12)

    # Add percentage labels on bars
    total = len(df)
    for p in ax.patches:
        count = int(p.get_height())
        pct = f"{100 * count / total:.1f}%"
        ax.annotate(
            f"{count}\n({pct})",
            (p.get_x() + p.get_width() / 2.0, count),
            ha="center", va="bottom", fontsize=10, fontweight="bold"
        )

    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/sentiment_distribution.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # Chart 2: Star Rating Distribution
    # ---------------------------------------------------------
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="rating", hue="rating", palette="viridis", legend=False)
    plt.title("Customer Star Rating Distribution (1 to 5 Stars)", fontsize=14, fontweight="bold")
    plt.xlabel("Star Rating", fontsize=12)
    plt.ylabel("Number of Reviews", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/rating_distribution.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # Chart 3: Sentiment Breakdown by Product
    # ---------------------------------------------------------
    product_sentiment = pd.crosstab(df["product_name"], df["sentiment"])[order]
    product_sentiment.plot(
        kind="barh",
        stacked=True,
        figsize=(10, 6),
        color=["#2ecc71", "#f1c40f", "#e74c3c"]
    )
    plt.title("Sentiment Breakdown by Product", fontsize=14, fontweight="bold")
    plt.xlabel("Number of Reviews", fontsize=12)
    plt.ylabel("Product", fontsize=12)
    plt.legend(title="Sentiment", loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/product_sentiment_breakdown.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # Chart 4: Positive vs. Negative Word Clouds
    # ---------------------------------------------------------
    pos_text = " ".join(df[df["sentiment"] == "Positive"]["cleaned_text"])
    neg_text = " ".join(df[df["sentiment"] == "Negative"]["cleaned_text"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    wc_pos = WordCloud(width=700, height=450, background_color="white", colormap="Greens").generate(pos_text)
    axes[0].imshow(wc_pos, interpolation="bilinear")
    axes[0].set_title("Most Frequent Words — Positive Reviews", fontsize=13, fontweight="bold")
    axes[0].axis("off")

    wc_neg = WordCloud(width=700, height=450, background_color="white", colormap="Reds").generate(neg_text)
    axes[1].imshow(wc_neg, interpolation="bilinear")
    axes[1].set_title("Most Frequent Words — Negative Reviews", fontsize=13, fontweight="bold")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/wordclouds_by_sentiment.png", dpi=300)
    plt.close()

    print(f"All 4 EDA charts successfully saved in: {CHARTS_DIR}/")


if __name__ == "__main__":
    run_preprocessing_and_eda()