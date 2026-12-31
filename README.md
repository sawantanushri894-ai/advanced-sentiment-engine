# advanced-sentiment-engine
# 💬 Advanced Sentiment Engine

An end-to-end Natural Language Processing (NLP) and Machine Learning project that analyzes e-commerce customer reviews using **VADER Lexicon Scoring**, **Aspect-Based Sentiment Analysis (ABSA)**, a **TF-IDF + Logistic Regression Classifier**, and an interactive **Streamlit Dashboard**.

---

## 📋 Internship Details
- **Full Name:** Anushri Sawant
- **Intern ID:** CIS1699
- **Organization:** CODTECH IT Solutions
- **Domain:** Data Science & Analytics
- **Duration:** 4 Weeks
- **Project Name:** Advanced Sentiment Engine (Project 28)

---

## 🚀 Key Features
- **Synthetic E-Commerce Dataset:** 1,200 customer reviews across 6 products and 6 key aspects (*Quality, Delivery, Price, Battery & Performance, Packaging, Customer Service*).
- **Text Preprocessing & EDA:** Lowercasing, regex cleaning, NLTK stopword removal, WordNet lemmatization, and 4 high-resolution EDA visualizations.
- **VADER Lexicon Analysis:** Rule-based compound polarity scoring for fast baseline sentiment classification.
- **Aspect-Based Sentiment Analysis (ABSA):** Sentence-level aspect detection and sentiment scoring to pinpoint product strengths and pain points.
- **Machine Learning Classifier:** TF-IDF (unigrams + bigrams) paired with Logistic Regression, evaluated via classification report and confusion matrix.
- **Interactive Streamlit Dashboard:** Filterable KPIs, EDA & ABSA charts, and a **Live Review Analyzer** that predicts sentiment and extracts aspects in real time.

---

## 📂 Project Structure
```text
advanced-sentiment-engine/
├── data/
│   ├── reviews.csv
│   ├── cleaned_reviews.csv
│   └── analyzed_reviews.csv
├── src/
│   ├── generate_dataset.py
│   ├── preprocess_and_eda.py
│   └── sentiment_models.py
├── outputs/
│   ├── charts/
│   │   ├── sentiment_distribution.png
│   │   ├── rating_distribution.png
│   │   ├── product_sentiment_breakdown.png
│   │   ├── wordclouds_by_sentiment.png
│   │   ├── aspect_sentiment_breakdown.png
│   │   └── ml_confusion_matrix.png
│   ├── screenshots/
│   ├── aspect_sentiment_details.csv
│   ├── aspect_sentiment_summary.csv
│   └── sentiment_model.joblib
├── dashboard/
│   └── app.py
├── .gitignore
├── PROJECT_REPORT.md
├── README.md
└── requirements.txt
