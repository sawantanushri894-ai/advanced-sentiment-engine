# Project Report: Advanced Sentiment Engine

| Field | Details |
| :--- | :--- |
| **Intern Name** | Anushri Sawant |
| **Intern ID** | CIS1699 |
| **Organization** | CODTECH IT Solutions |
| **Domain** | Data Science & Analytics |
| **Duration** | 4 Weeks |
| **Project Title** | Project 28: Advanced Sentiment Engine |
| **Repository** | `sawantanushri894-ai/advanced-sentiment-engine` |

---

## 1. Executive Summary & Objective
E-commerce platforms receive thousands of customer reviews daily, making manual feedback analysis impractical. The objective of **Advanced Sentiment Engine** is to build an end-to-end Natural Language Processing (NLP) and Machine Learning pipeline that:
1. Classifies overall customer sentiment (**Positive, Neutral, Negative**) using both lexicon-based (**VADER**) and supervised ML (**TF-IDF + Logistic Regression**) approaches.
2. Extracts granular, sentence-level **Aspect-Based Sentiment Analysis (ABSA)** across six key e-commerce dimensions (*Quality, Delivery, Price, Battery & Performance, Packaging, Customer Service*).
3. Delivers actionable insights and real-time review testing through an interactive **Streamlit Dashboard**.

---

## 2. Tech Stack & Project Architecture
* **Language:** Python 3
* **Data Processing:** Pandas, NumPy, Regex (`re`)
* **NLP & Lexicon Scoring:** NLTK (VADER SentimentIntensityAnalyzer, Stopwords, WordNet Lemmatizer)
* **Machine Learning:** Scikit-Learn (`TfidfVectorizer`, `LogisticRegression`, `Pipeline`), Joblib
* **Visualization:** Matplotlib, Seaborn, WordCloud
* **Web Dashboard:** Streamlit

### Pipeline Workflow
1. `src/generate_dataset.py` $\rightarrow$ Generates 1,200 structured e-commerce customer reviews (`data/reviews.csv`).
2. `src/preprocess_and_eda.py` $\rightarrow$ Cleans text, outputs `data/cleaned_reviews.csv`, and saves 4 EDA charts.
3. `src/sentiment_models.py` $\rightarrow$ Runs VADER scoring, ABSA extraction, trains the TF-IDF + Logistic Regression model, exports `outputs/sentiment_model.joblib`, and saves 2 model evaluation charts.
4. `dashboard/app.py` $\rightarrow$ Loads processed data and the trained model into an interactive 3-tab Streamlit web application.

---

## 3. Dataset Overview & Text Preprocessing
* **Dataset (`data/reviews.csv`):** 1,200 synthetic e-commerce reviews spanning 6 products (*AeroSound Wireless Headphones, PulseFit Smart Watch Pro, VoltCharge 20000mAh Power Bank, LumaDesk LED Study Lamp, BrewMaster Electric Kettle, ErgoGlide Wireless Mouse*).
* **Columns:** `review_id`, `product_name`, `category`, `rating` (1–5), `review_text`, `review_date`, `verified_purchase`, `sentiment`.
* **Class Distribution:** ~55% Positive, ~20% Neutral, ~25% Negative.

### Text Cleaning Steps (`src/preprocess_and_eda.py`)
1. Lowercased all review text to standardize vocabulary.
2. Stripped punctuation, numbers, and special characters using regular expressions.
3. Removed English stopwords (NLTK corpus) and short tokens ($\le 2$ characters).
4. Applied **WordNet Lemmatization** to reduce inflected words to their base forms.

---

## 4. Exploratory Data Analysis (EDA)
Visualizations generated in `outputs/charts/` highlight overall customer satisfaction, star-rating skew, product-level trends, and dominant vocabulary:

* **Overall Sentiment Distribution:** `outputs/charts/sentiment_distribution.png`
* **Star Rating Distribution:** `outputs/charts/rating_distribution.png`
* **Product-Level Sentiment Breakdown:** `outputs/charts/product_sentiment_breakdown.png`
* **Positive vs. Negative Word Clouds:** `outputs/charts/wordclouds_by_sentiment.png`

![Sentiment Distribution](outputs/charts/sentiment_distribution.png)
![Product Sentiment Breakdown](outputs/charts/product_sentiment_breakdown.png)
![Word Clouds](outputs/charts/wordclouds_by_sentiment.png)

---

## 5. NLP & Machine Learning Methodology

### A. VADER Lexicon Sentiment Analysis
* Applied NLTK's **VADER** directly to raw review text to preserve punctuation and intensity cues.
* Mapped compound polarity scores to sentiment labels: **Positive** ($\ge 0.05$), **Neutral** ($-0.05$ to $0.05$), and **Negative** ($\le -0.05$).

### B. Aspect-Based Sentiment Analysis (ABSA)
* Split each review into individual sentences and matched domain keywords across 6 product aspects: **Quality, Delivery, Price, Battery & Performance, Packaging, and Customer Service**.
* Scored each aspect-matched sentence with VADER and aggregated results into `outputs/aspect_sentiment_summary.csv`.

![Aspect-Based Sentiment Breakdown](outputs/charts/aspect_sentiment_breakdown.png)

### C. Supervised ML Classifier (TF-IDF + Logistic Regression)
* **Feature Extraction:** `TfidfVectorizer(ngram_range=(1, 2), max_features=3000)` capturing both single keywords and two-word phrases.
* **Model:** `LogisticRegression(max_iter=1000)` trained on an 80/20 stratified train-test split.
* **Evaluation:** Assessed using Accuracy, Precision, Recall, F1-Score, and a Confusion Matrix (`outputs/charts/ml_confusion_matrix.png`).
* **Serialization:** Saved the end-to-end Scikit-Learn pipeline to `outputs/sentiment_model.joblib` for real-time inference in Streamlit.

![Confusion Matrix](outputs/charts/ml_confusion_matrix.png)

---

## 6. Interactive Streamlit Dashboard (`dashboard/app.py`)
The Streamlit dashboard brings the entire pipeline together for non-technical stakeholders:
1. **Sidebar Filters & KPIs:** Displays live totals (**1,200 reviews**, **54.8% Positive**, **24.2% Negative**, **3.48 / 5.0 average star rating**) with dynamic product and sentiment filters.
2. **Overview & Charts Tab:** Displays saved EDA and ML evaluation visuals alongside a filterable table of analyzed reviews.
3. **Aspect-Based Analysis Tab:** Shows overall and product-specific aspect sentiment breakdowns to pinpoint operational bottlenecks.
4. **Live Review Analyzer Tab:** Accepts any custom review and immediately outputs the ML prediction, class probabilities, VADER compound score, and sentence-level aspect sentiments.

### Dashboard Screenshots
![Dashboard Overview & Live Analyzer](<img width="1600" height="880" alt="image" src="https://github.com/user-attachments/assets/736461b2-5ac6-433e-b477-cfce3dd4a361" />
)
![EDA & Model Evaluation Visuals](<img width="1600" height="833" alt="image" src="https://github.com/user-attachments/assets/2c12cb07-67e6-4c50-9e91-f7beb6a58328" />
)

### Live Review Analyzer Sample Output
Testing a mixed review (*"The build quality feels super sturdy and battery life lasts for days. However, the delivery was delayed and the packaging arrived slightly crushed."*):
* **ML Model Prediction:** Positive (**60.19%** Positive, **21.17%** Neutral, **18.64%** Negative)
* **VADER Lexicon Prediction:** Positive (Compound Score: **0.126**)
* **Detected Aspects:**
  * **Quality:** Positive (`0.599`)
  * **Battery & Performance:** Positive (`0.599`)
  * **Delivery:** Negative (`-0.528`)
  * **Packaging:** Negative (`-0.528`)

![Live Review Analyzer Results](<img width="1600" height="812" alt="image" src="https://github.com/user-attachments/assets/33fc9e44-6be2-4584-937d-48a643f7c48f" />
)

---

## 7. Key Insights & Business Impact
* **Actionable Granularity:** Overall star ratings hide mixed feedback (e.g., great product quality paired with damaged packaging). ABSA isolates these exact pain points so logistics, product, and support teams can act independently.
* **Dual-Model Reliability:** Pairing rule-based VADER scoring with a supervised TF-IDF + Logistic Regression classifier balances zero-shot interpretability with domain-specific predictive accuracy.

---

## 8. Future Enhancements
* Integrate transformer-based models (e.g., DistilBERT or RoBERTa) for deeper contextual and sarcasm handling.
* Add bulk CSV upload functionality in the Streamlit dashboard for batch sentiment scoring.
* Deploy the Streamlit app to Streamlit Community Cloud for public live access.
