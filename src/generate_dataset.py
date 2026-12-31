"""
Step 2: Synthetic E-Commerce Customer Reviews Dataset Generator
Project: Advanced Sentiment Engine (CODTECH Internship - Project 28)
Author: Anushri Sawant (CIS1699)
"""

import os
import random
from datetime import datetime, timedelta
import pandas as pd

# Set seed for reproducibility
random.seed(42)

# Product catalog
PRODUCTS = [
    ("AeroSound Wireless Headphones", "Electronics"),
    ("PulseFit Smart Watch Pro", "Electronics"),
    ("VoltCharge 20000mAh Power Bank", "Electronics"),
    ("LumaDesk LED Study Lamp", "Home & Office"),
    ("BrewMaster Electric Kettle", "Home & Kitchen"),
    ("ErgoGlide Wireless Mouse", "Accessories"),
]

# Aspect-specific review snippets grouped by sentiment
POSITIVE_SNIPPETS = {
    "quality": [
        "The build quality feels super sturdy and premium.",
        "Amazing craftsmanship and durable material.",
        "Quality exceeded my expectations for this category.",
    ],
    "delivery": [
        "Delivery was lightning fast and arrived a day early.",
        "Shipping was smooth and tracking updates were accurate.",
        "Received the order right on time without any hassle.",
    ],
    "price": [
        "Great value for the price, totally worth every penny.",
        "Very affordable compared to similar brands.",
        "The pricing is unbeatable for the features offered.",
    ],
    "battery": [
        "Battery life lasts for days on a single charge.",
        "Performance is super smooth and battery backup is impressive.",
        "Fast charging and long-lasting battery performance.",
    ],
    "packaging": [
        "Packaging was neat, secure, and completely damage-free.",
        "Came in a well-protected box with nice unboxing experience.",
    ],
    "service": [
        "Customer service was polite and resolved my query quickly.",
        "Support team responded within hours and was very helpful.",
    ],
}

NEUTRAL_SNIPPETS = {
    "quality": [
        "The build quality is decent, nothing extraordinary.",
        "Average quality for everyday use, does the job.",
    ],
    "delivery": [
        "Delivery took the standard time, no major delays.",
        "Shipping was okay, arrived on the expected date.",
    ],
    "price": [
        "Price is fair, neither too cheap nor too expensive.",
        "Reasonably priced, though you can find similar options.",
    ],
    "battery": [
        "Battery life is average and lasts about a day.",
        "Performance is acceptable for basic daily tasks.",
    ],
    "packaging": [
        "Standard packaging, nothing fancy but kept the item safe.",
    ],
    "service": [
        "Customer service was okay, took a couple of days to reply.",
    ],
}

NEGATIVE_SNIPPETS = {
    "quality": [
        "Terrible build quality, it feels cheap and fragile.",
        "Stopped working properly after just a week, poor quality.",
        "Very disappointed with the defective material.",
    ],
    "delivery": [
        "Delivery was delayed by almost a week with no updates.",
        "Worst shipping experience, the package arrived way too late.",
    ],
    "price": [
        "Completely overpriced for what you actually get.",
        "Waste of money, definitely not worth the high price.",
    ],
    "battery": [
        "Battery drains way too fast and overheats during charging.",
        "Horrible battery life, barely lasts a couple of hours.",
    ],
    "packaging": [
        "The packaging was torn and the box arrived badly crushed.",
        "Poor packaging with zero bubble wrap or protection.",
    ],
    "service": [
        "Customer service was unhelpful and ignored my refund request.",
        "Rude support team and terrible return experience.",
    ],
}


def generate_review(sentiment_label):
    """Build a 2-to-3 sentence review combining random aspects."""
    aspects = random.sample(list(POSITIVE_SNIPPETS.keys()), k=random.randint(2, 3))
    sentences = []

    for aspect in aspects:
        if sentiment_label == "Positive":
            # Mostly positive, occasional neutral remark for realism
            pool = POSITIVE_SNIPPETS[aspect] if random.random() < 0.85 else NEUTRAL_SNIPPETS[aspect]
        elif sentiment_label == "Negative":
            pool = NEGATIVE_SNIPPETS[aspect] if random.random() < 0.85 else NEUTRAL_SNIPPETS[aspect]
        else:
            # Neutral reviews mix neutral, positive, and negative comments
            roll = random.random()
            if roll < 0.6:
                pool = NEUTRAL_SNIPPETS[aspect]
            elif roll < 0.8:
                pool = POSITIVE_SNIPPETS[aspect]
            else:
                pool = NEGATIVE_SNIPPETS[aspect]

        sentences.append(random.choice(pool))

    return " ".join(sentences)


def create_dataset(num_rows=1200, output_path="data/reviews.csv"):
    """Generate the synthetic dataset and save it to CSV."""
    rows = []
    start_date = datetime(2025, 1, 1)

    # Realistic e-commerce distribution: ~55% Positive, ~20% Neutral, ~25% Negative
    sentiment_choices = ["Positive", "Neutral", "Negative"]
    sentiment_weights = [0.55, 0.20, 0.25]

    for i in range(1, num_rows + 1):
        product_name, category = random.choice(PRODUCTS)
        sentiment = random.choices(sentiment_choices, weights=sentiment_weights, k=1)[0]

        if sentiment == "Positive":
            rating = random.choices([4, 5], weights=[0.35, 0.65], k=1)[0]
        elif sentiment == "Neutral":
            rating = 3
        else:
            rating = random.choices([1, 2], weights=[0.60, 0.40], k=1)[0]

        review_date = start_date + timedelta(days=random.randint(0, 365))
        review_text = generate_review(sentiment)

        rows.append({
            "review_id": f"REV-{i:04d}",
            "product_name": product_name,
            "category": category,
            "rating": rating,
            "review_text": review_text,
            "review_date": review_date.strftime("%Y-%m-%d"),
            "verified_purchase": random.choices(["Yes", "No"], weights=[0.85, 0.15], k=1)[0],
            "sentiment": sentiment,
        })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Dataset successfully saved to: {output_path}")
    print(f"Total rows: {len(df)}")
    print("\nSentiment Distribution:")
    print(df["sentiment"].value_counts())


if __name__ == "__main__":
    create_dataset()