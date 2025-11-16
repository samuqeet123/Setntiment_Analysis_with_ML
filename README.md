# Sentiment Analysis with Machine Learning — Complete Project

This repository contains my end-to-end **Sentiment Analysis** project completed as part of the **TechmaZone Machine Learning Training Program**.
The goal of the project was to build, compare, and evaluate multiple machine-learning models for classifying text into **Positive, Negative, or Neutral** sentiments using a dataset of ~27K tweets.


## Project Objectives

* Understand and implement the **complete ML pipeline**
* Perform **text cleaning** and preprocessing
* Apply **TF-IDF** and **Count Vectorization**
* Train and tune multiple ML models
* Evaluate performance using standard metrics
* Compare models and select the best one
* Build helper functions such as real-time prediction

## Project Workflow

### 1. Data Exploration & Cleaning

* Loaded dataset (27,000+ tweets with demographic info)
* Checked nulls, duplicates, and data types
* Performed EDA including sentiment distribution
* Created a custom text cleaning pipeline:

  * Lowercasing
  * URL removal
  * Removing mentions, hashtags, punctuation
  * Extra whitespace cleanup

### 2. Feature Engineering

* Implemented 'TF-IDF Vectorization'
* Experimented with hyperparameters:

  * `max_features`: 1000, 5000, 10000
  * `ngram_range`: (1,1), (1,2), (1,3)
  * `min_df`, `max_df` tuning
* Performed grid search over 36+ combinations
* Compared TF-IDF vs CountVectorizer
* Selected best TF-IDF configuration based on cross-validated accuracy

### 3 Model Implementation

Implemented and tuned multiple ML models:

| Model               | Tuned Hyperparameters                   |
| ------------------- | --------------------------------------- |
| Logistic Regression | C = 1                                   |
| Naive Bayes         | alpha = 1                               |
| Decision Tree       | max_depth = None, min_samples_split = 5 |
| Linear SVM          | C = 0.1                                 |
| Random Forest       | n_estimators = 100, max_depth = None    |

### 4 Model Evaluation

Each model was evaluated on:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

Best Model: Random Forest Classifier

* F1 Score: ~0.698
* Best overall balance between precision/recall across classes

### 5 Visualizations

The project includes:

* Sentiment distribution plot
* F1-score comparison bar chart
* Confusion matrices for all models
* Feature importance (for tree-based models)

### 6 Advanced Features

* Applied cross-validation on the best model
* Completed error analysis
* Implemented a **real-time sentiment prediction function**

  ```python
  predict_sentiment("I love this product!")
  ```

---

## Repository Structure

```
Sentiment-Analysis-ML
│
├── notebooks/
│   └── Sentiment_Analysis_with_ML.ipynb
│
├── data/
│   └── train.csv  (not included publicly)
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── evaluation.py
│   └── utils.py
│
├── results/
│   ├── confusion_matrices/
│   ├── model_comparison.png
│   └── feature_importance.png
│
├── README.md
└── requirements.txt

## Tech Stack

* Python
* Pandas, NumPy
* Scikit-Learn
* Matplotlib, Seaborn
* Regex for text cleaning

## How to Run the Project

# Clone this repository
git clone <your-repo-link>

# Navigate to folder
cd sentiment-analysis-ml

# Install dependencies
pip install -r requirements.txt

# Run the notebook
jupyter notebook
```

## Key Learnings

* Handling and preprocessing unstructured text data
* Choosing effective vectorizers for NLP tasks
* Hyperparameter tuning with GridSearchCV
* Comparing model performance with real metrics
* Interpreting ML results (feature importances, error analysis)
* Building a small real-time prediction system

Author Abdul Muqeet Burki
Aspiring Data Scientist | Excel & Power BI Enthusiast | Python Learner
