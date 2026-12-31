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

## 📊 Dataset Summary
- **Total Reviews:** 1,200 e-commerce customer reviews across 6 products
- **Sentiment Breakdown:** 54.8% Positive (657) | 21.0% Neutral (252) | 24.2% Negative (291)
- **Average Star Rating:** 3.48 / 5.0
- **Tracked Aspects:** Quality, Delivery, Price, Battery & Performance, Packaging, Customer Service

---

## 🚀 Key Features
- **Text Cleaning & Preprocessing:** Lowercasing, regex punctuation removal, NLTK stopword filtering, and WordNet lemmatization.
- **Exploratory Data Analysis (EDA):** Saved high-resolution charts covering sentiment distribution, star ratings, product-level breakdowns, and Positive vs. Negative word clouds.
- **VADER Lexicon Scoring:** Fast, rule-based compound polarity scoring on raw customer reviews.
- **Aspect-Based Sentiment Analysis (ABSA):** Sentence-level aspect detection and sentiment scoring to isolate product strengths and pain points.
- **Supervised ML Classifier:** TF-IDF (unigrams + bigrams) paired with Logistic Regression, evaluated via classification report and confusion matrix, and exported with `joblib`.
- **Interactive Streamlit Dashboard:** Filterable KPIs, embedded EDA/ABSA charts, and a **Live Review Analyzer** that returns ML class probabilities, VADER scores, and detected aspects in real time.

---

## 🛠️ Tech Stack
- **Language:** Python 3
- **Data & NLP:** Pandas, NumPy, NLTK (VADER, Stopwords, WordNet)
- **Machine Learning:** Scikit-Learn (`TfidfVectorizer`, `LogisticRegression`, `Pipeline`), Joblib
- **Visualization:** Matplotlib, Seaborn, WordCloud
- **Dashboard:** Streamlit

---

## 📂 Project Structure
```text
advanced-sentiment-engine/
├── dashboard/
│   └── app.py
├── data/
│   ├── analyzed_reviews.csv
│   ├── cleaned_reviews.csv
│   └── reviews.csv
├── outputs/
│   ├── charts/
│   │   ├── aspect_sentiment_breakdown.png
│   │   ├── ml_confusion_matrix.png
│   │   ├── product_sentiment_breakdown.png
│   │   ├── rating_distribution.png
│   │   ├── sentiment_distribution.png
│   │   └── wordclouds_by_sentiment.png
│   ├── screenshots/
│   │   ├── dashboard_eda_charts.png
│   │   ├── dashboard_live_results.png
│   │   └── dashboard_live_top.png
│   ├── aspect_sentiment_details.csv
│   ├── aspect_sentiment_summary.csv
│   └── sentiment_model.joblib
├── src/
│   ├── generate_dataset.py
│   ├── preprocess_and_eda.py
│   └── sentiment_models.py
├── .gitignore
├── PROJECT_REPORT.md
├── README.md
└── requirements.txt
