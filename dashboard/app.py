"""
Step 5: Interactive Streamlit Dashboard — Advanced Sentiment Engine
Project: Advanced Sentiment Engine (CODTECH Internship - Project 28)
Author: Anushri Sawant (CIS1699)
"""

import os
import re
import joblib
import pandas as pd
import streamlit as st
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Page configuration
st.set_page_config(
    page_title="Advanced Sentiment Engine",
    page_icon="💬",
    layout="wide",
)

# Download NLTK assets if needed
nltk.download("vader_lexicon", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

ASPECT_KEYWORDS = {
    "Quality": ["quality", "build", "sturdy", "durable", "craftsmanship", "cheap", "fragile", "defective", "material"],
    "Delivery": ["delivery", "shipping", "arrived", "delayed", "late", "tracking", "time", "fast"],
    "Price": ["price", "value", "penny", "affordable", "pricing", "overpriced", "money", "worth", "fair", "priced"],
    "Battery & Performance": ["battery", "charge", "charging", "performance", "drains", "overheats", "backup", "smooth"],
    "Packaging": ["packaging", "box", "unboxing", "torn", "crushed", "bubble", "protection", "protected"],
    "Customer Service": ["service", "support", "query", "refund", "return", "rude", "helpful", "unhelpful", "polite"],
}


@st.cache_data
def load_data():
    reviews = pd.read_csv("data/analyzed_reviews.csv")
    aspect_summary = pd.read_csv("outputs/aspect_sentiment_summary.csv", index_col=0)
    aspect_details = pd.read_csv("outputs/aspect_sentiment_details.csv")
    return reviews, aspect_summary, aspect_details


@st.cache_resource
def load_nlp_tools():
    model = joblib.load("outputs/sentiment_model.joblib")
    sia = SentimentIntensityAnalyzer()
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    return model, sia, stop_words, lemmatizer


def clean_text(text, stop_words, lemmatizer):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words and len(w) > 2]
    return " ".join(tokens)


def vader_label(compound):
    if compound >= 0.05:
        return "Positive"
    elif compound <= -0.05:
        return "Negative"
    return "Neutral"


def analyze_live_aspects(review_text, sia):
    results = []
    sentences = re.split(r"[.!?]+", review_text)
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        lower_sent = sentence.lower()
        score = sia.polarity_scores(sentence)["compound"]
        label = vader_label(score)
        for aspect, keywords in ASPECT_KEYWORDS.items():
            if any(kw in lower_sent for kw in keywords):
                results.append({
                    "Aspect": aspect,
                    "Sentiment": label,
                    "VADER Score": round(score, 3),
                    "Matched Sentence": sentence,
                })
    return pd.DataFrame(results)


# Load resources
df, aspect_summary, aspect_details = load_data()
ml_model, sia, stop_words, lemmatizer = load_nlp_tools()

# ---------------------------------------------------------
# Sidebar Filters
# ---------------------------------------------------------
st.sidebar.title("Filters")
selected_products = st.sidebar.multiselect(
    "Select Product(s)",
    options=sorted(df["product_name"].unique()),
    default=sorted(df["product_name"].unique()),
)
selected_sentiments = st.sidebar.multiselect(
    "Select Sentiment(s)",
    options=["Positive", "Neutral", "Negative"],
    default=["Positive", "Neutral", "Negative"],
)

filtered_df = df[
    (df["product_name"].isin(selected_products)) &
    (df["sentiment"].isin(selected_sentiments))
]

st.sidebar.markdown("---")
st.sidebar.caption("CODTECH Data Science & Analytics Internship\n\nProject 28 | Anushri Sawant (CIS1699)")

# ---------------------------------------------------------
# Main Header & KPIs
# ---------------------------------------------------------
st.title("💬 Advanced Sentiment Engine")
st.markdown("Interactive NLP & Machine Learning dashboard for E-Commerce Customer Reviews (**VADER + ABSA + TF-IDF Classifier**).")

col1, col2, col3, col4 = st.columns(4)
total_reviews = len(filtered_df)
pos_pct = (filtered_df["sentiment"] == "Positive").mean() * 100 if total_reviews else 0
neg_pct = (filtered_df["sentiment"] == "Negative").mean() * 100 if total_reviews else 0
avg_rating = filtered_df["rating"].mean() if total_reviews else 0

col1.metric("Total Reviews", f"{total_reviews:,}")
col2.metric("Positive Sentiment", f"{pos_pct:.1f}%")
col3.metric("Negative Sentiment", f"{neg_pct:.1f}%")
col4.metric("Average Star Rating", f"{avg_rating:.2f} / 5.0")

st.markdown("---")

# ---------------------------------------------------------
# Tabs
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📊 Overview & Charts", "🔍 Aspect-Based Analysis", "⚡ Live Review Analyzer"])

# --- TAB 1: Overview & Charts ---
with tab1:
    st.subheader("EDA & Model Evaluation Visuals")
    c1, c2 = st.columns(2)

    chart_paths = [
        ("outputs/charts/sentiment_distribution.png", "Overall Sentiment Distribution"),
        ("outputs/charts/product_sentiment_breakdown.png", "Sentiment Breakdown by Product"),
        ("outputs/charts/wordclouds_by_sentiment.png", "Word Clouds (Positive vs Negative)"),
        ("outputs/charts/ml_confusion_matrix.png", "TF-IDF + Logistic Regression Confusion Matrix"),
    ]

    for idx, (path, caption) in enumerate(chart_paths):
        target_col = c1 if idx % 2 == 0 else c2
        if os.path.exists(path):
            target_col.image(path, caption=caption, use_container_width=True)

    st.subheader("Sample Analyzed Reviews")
    st.dataframe(
        filtered_df[["review_id", "product_name", "rating", "sentiment", "vader_sentiment", "vader_compound", "review_text"]].head(20),
        use_container_width=True,
    )

# --- TAB 2: Aspect-Based Analysis ---
with tab2:
    st.subheader("Aspect-Level Sentiment Breakdown")
    if os.path.exists("outputs/charts/aspect_sentiment_breakdown.png"):
        st.image("outputs/charts/aspect_sentiment_breakdown.png", use_container_width=True)

    st.subheader("Aspect Summary Table")
    st.dataframe(aspect_summary, use_container_width=True)

    st.subheader("Filter Aspect Mentions by Product")
    chosen_product = st.selectbox("Choose a product to inspect:", sorted(df["product_name"].unique()))
    prod_aspects = aspect_details[aspect_details["product_name"] == chosen_product]
    prod_pivot = (
        prod_aspects.groupby(["aspect", "aspect_sentiment"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0)
    )
    st.bar_chart(prod_pivot)

# --- TAB 3: Live Review Analyzer ---
with tab3:
    st.subheader("Test Any Customer Review Live")
    sample_text = (
        "The build quality feels super sturdy and battery life lasts for days. "
        "However, the delivery was delayed and the packaging arrived slightly crushed."
    )
    user_review = st.text_area("Enter a product review to analyze:", value=sample_text, height=130)

    if st.button("Analyze Review", type="primary"):
        if not user_review.strip():
            st.warning("Please enter a review first.")
        else:
            # 1. ML Prediction
            cleaned = clean_text(user_review, stop_words, lemmatizer)
            ml_pred = ml_model.predict([cleaned])[0]
            ml_probs = ml_model.predict_proba([cleaned])[0]
            prob_df = pd.DataFrame({"Sentiment": ml_model.classes_, "Confidence (%)": (ml_probs * 100).round(2)})

            # 2. VADER Prediction
            vader_scores = sia.polarity_scores(user_review)
            vader_pred = vader_label(vader_scores["compound"])

            # Display results
            r1, r2, r3 = st.columns(3)
            r1.metric("ML Model Prediction", ml_pred)
            r2.metric("VADER Lexicon Prediction", vader_pred)
            r3.metric("VADER Compound Score", f"{vader_scores['compound']:.3f}")

            st.markdown("#### ML Model Class Probabilities")
            st.dataframe(prob_df.set_index("Sentiment"), use_container_width=True)

            # 3. Aspect-Based Breakdown
            st.markdown("#### Detected Aspects & Sentence-Level Sentiment")
            live_aspects = analyze_live_aspects(user_review, sia)
            if not live_aspects.empty:
                st.dataframe(live_aspects, use_container_width=True)
            else:
                st.info("No specific product aspects (Quality, Delivery, Price, Battery, Packaging, Service) were detected in this review.")