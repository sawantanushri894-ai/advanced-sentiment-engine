"""
Step 4: NLP & ML Models (VADER + Aspect-Based Sentiment Analysis + TF-IDF Classifier)
Project: Advanced Sentiment Engine (CODTECH Internship - Project 28)
Author: Anushri Sawant (CIS1699)
"""

import os
import re
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download VADER lexicon (runs once)
nltk.download("vader_lexicon", quiet=True)

sns.set_theme(style="whitegrid")
CHARTS_DIR = "outputs/charts"
os.makedirs(CHARTS_DIR, exist_ok=True)

# Aspect keyword mapping for Aspect-Based Sentiment Analysis (ABSA)
ASPECT_KEYWORDS = {
    "Quality": ["quality", "build", "sturdy", "durable", "craftsmanship", "cheap", "fragile", "defective", "material"],
    "Delivery": ["delivery", "shipping", "arrived", "delayed", "late", "tracking", "time", "fast"],
    "Price": ["price", "value", "penny", "affordable", "pricing", "overpriced", "money", "worth", "fair", "priced"],
    "Battery & Performance": ["battery", "charge", "charging", "performance", "drains", "overheats", "backup", "smooth"],
    "Packaging": ["packaging", "box", "unboxing", "torn", "crushed", "bubble", "protection", "protected"],
    "Customer Service": ["service", "support", "query", "refund", "return", "rude", "helpful", "unhelpful", "polite"],
}


def vader_label(compound_score):
    """Convert VADER compound score to a sentiment category."""
    if compound_score >= 0.05:
        return "Positive"
    elif compound_score <= -0.05:
        return "Negative"
    return "Neutral"


def extract_aspect_sentiments(df, sia):
    """Split each review into sentences and score mentioned aspects with VADER."""
    aspect_records = []

    for _, row in df.iterrows():
        sentences = re.split(r"[.!?]+", str(row["review_text"]))
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            lower_sent = sentence.lower()
            score = sia.polarity_scores(sentence)["compound"]
            label = vader_label(score)

            for aspect, keywords in ASPECT_KEYWORDS.items():
                if any(kw in lower_sent for kw in keywords):
                    aspect_records.append({
                        "review_id": row["review_id"],
                        "product_name": row["product_name"],
                        "aspect": aspect,
                        "vader_score": score,
                        "aspect_sentiment": label,
                    })

    return pd.DataFrame(aspect_records)


def run_models():
    """Execute VADER, ABSA, and TF-IDF + Logistic Regression pipeline."""
    df = pd.read_csv("data/cleaned_reviews.csv")
    df["cleaned_text"] = df["cleaned_text"].fillna("")
    sia = SentimentIntensityAnalyzer()

    # ---------------------------------------------------------
    # 1. VADER Lexicon Sentiment Scoring
    # ---------------------------------------------------------
    print("=" * 55)
    print("1. RUNNING VADER LEXICON SENTIMENT ANALYSIS")
    print("=" * 55)
    df["vader_compound"] = df["review_text"].apply(lambda x: sia.polarity_scores(str(x))["compound"])
    df["vader_sentiment"] = df["vader_compound"].apply(vader_label)

    vader_acc = accuracy_score(df["sentiment"], df["vader_sentiment"])
    print(f"VADER Accuracy vs Ground Truth: {vader_acc * 100:.2f}%\n")

    # Save enriched reviews for the Streamlit dashboard
    df.to_csv("data/analyzed_reviews.csv", index=False)

    # ---------------------------------------------------------
    # 2. Aspect-Based Sentiment Analysis (ABSA)
    # ---------------------------------------------------------
    print("=" * 55)
    print("2. RUNNING ASPECT-BASED SENTIMENT ANALYSIS (ABSA)")
    print("=" * 55)
    aspect_df = extract_aspect_sentiments(df, sia)
    aspect_df.to_csv("outputs/aspect_sentiment_details.csv", index=False)

    aspect_summary = (
        aspect_df.groupby(["aspect", "aspect_sentiment"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0)
    )
    aspect_summary["Avg_VADER_Score"] = aspect_df.groupby("aspect")["vader_score"].mean().round(3)
    aspect_summary.to_csv("outputs/aspect_sentiment_summary.csv")
    print(aspect_summary, "\n")

    # Chart: Aspect-Level Sentiment Breakdown
    aspect_plot_data = aspect_summary[["Positive", "Neutral", "Negative"]]
    aspect_plot_data.plot(
        kind="bar",
        stacked=True,
        figsize=(10, 6),
        color=["#2ecc71", "#f1c40f", "#e74c3c"],
    )
    plt.title("Aspect-Based Sentiment Breakdown Across Reviews", fontsize=14, fontweight="bold")
    plt.xlabel("Product Aspect", fontsize=12)
    plt.ylabel("Number of Mentions", fontsize=12)
    plt.xticks(rotation=25, ha="right")
    plt.legend(title="Sentiment")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/aspect_sentiment_breakdown.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # 3. Machine Learning Model: TF-IDF + Logistic Regression
    # ---------------------------------------------------------
    print("=" * 55)
    print("3. TRAINING TF-IDF + LOGISTIC REGRESSION CLASSIFIER")
    print("=" * 55)
    X = df["cleaned_text"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    ml_acc = accuracy_score(y_test, y_pred)
    print(f"TF-IDF + Logistic Regression Test Accuracy: {ml_acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Save trained ML model for Streamlit live predictions
    joblib.dump(pipeline, "outputs/sentiment_model.joblib")
    print("Trained ML model saved to: outputs/sentiment_model.joblib")

    # Chart: Confusion Matrix
    labels = ["Positive", "Neutral", "Negative"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("TF-IDF + Logistic Regression — Confusion Matrix", fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Sentiment", fontsize=11)
    plt.ylabel("Actual Sentiment", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/ml_confusion_matrix.png", dpi=300)
    plt.close()

    print(f"All model charts saved in: {CHARTS_DIR}/")


if __name__ == "__main__":
    run_models()