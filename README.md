# Telecom Customer Churn Analysis

![License](https://img.shields.io/badge/license-MIT-blue)

This repository contains a machine learning project that predicts whether a telecom customer will stay, churn or join, and identifies the key factors that drive customer churn. The project compares seven classification algorithms with hyperparameter tuning, handles class imbalance with SMOTE, and combines the models through a soft-voting ensemble.

## Table of Contents
1. [Introduction](#introduction)
2. [Dataset](#dataset)
3. [Project Objectives](#project-objectives)
4. [Data Processing](#data-processing)
5. [Exploratory Data Analysis](#exploratory-data-analysis)
6. [Algorithms Used](#algorithms-used)
7. [Ensemble Method](#ensemble-method)
8. [Model Comparison](#model-comparison)
9. [Project Conclusion](#project-conclusion)
10. [License](#license)

## Introduction
Customer churn is one of the most important metrics for subscription businesses such as telecom providers. Acquiring a new customer usually costs far more than retaining an existing one, so being able to identify customers who are likely to leave gives a business the chance to act before they do.

This project builds and compares multiple machine learning models to classify customers into three groups: **Stayed**, **Churned** and **Joined**. Beyond prediction, the project focuses on understanding *why* customers churn, so that the results can be turned into practical retention strategies.

## Dataset
The dataset (`telecom_customer_churn.csv`) contains information on **7,043 customers** across **38 columns**, covering:

1. **Demographics:** Gender, age, marital status and number of dependents.
2. **Location:** City, zip code, latitude and longitude.
3. **Account Information:** Tenure in months, number of referrals, offer, contract type, payment method and paperless billing.
4. **Services:** Phone service, multiple lines, internet service and type, online security, online backup, device protection, premium tech support, streaming services and unlimited data.
5. **Charges:** Monthly charge, total charges, total refunds, extra data charges, long distance charges and total revenue.
6. **Target Variable:** Customer Status (Stayed 67%, Churned 26.5%, Joined 6.4%), along with Churn Category and Churn Reason for churned customers.

## Project Objectives
1. **Data Cleaning:** Handle missing values correctly so that no customers are lost from the analysis.

2. **Exploratory Data Analysis:** Visualize how churn varies across contract types, payment methods, internet types and customer demographics.

3. **Class Imbalance Handling:** Apply SMOTE to balance the three customer classes in the training data.

4. **Algorithm Implementation:** Train and evaluate a diverse set of classification algorithms.

5. **Hyperparameter Tuning:** Optimize each algorithm using GridSearchCV with 5-fold cross-validation.

6. **Ensemble Method:** Combine the tuned models through a soft-voting classifier.

7. **Feature Importance Analysis:** Identify the features that have the greatest influence on churn.

## Data Processing

### 1. Feature Removal
   - Dropped location columns (`City`, `Zip Code`, `Latitude`, `Longitude`), which are not useful as general predictors.
   - Dropped `Churn Category` and `Churn Reason`, since these are only filled in for customers who have already churned and would leak the answer to the model.
   - Dropped `Offer`, which had over 50% missing values.
   - Removed `Customer ID` from the features, as it is a unique identifier and not a predictor.

### 2. Handling Missing Values
   - Customers without internet service had blank values in every internet-related column, and customers without phone service had blanks in the phone-related columns.
   - Since these blanks mean "not subscribed", they were filled with `No`, `None` or `0` instead of being dropped. This keeps all **7,043 customers** in the analysis.

### 3. Encoding
   - **Binary Encoding:** Yes/No columns (such as `Married`, `Paperless Billing`, `Unlimited Data` and the streaming services) were mapped to 1 and 0.
   - **One-Hot Encoding:** Multi-category columns (`Contract`, `Payment Method`, `Internet Type`, `Internet Service`) were one-hot encoded.

### 4. Train-Test Split and Scaling
   - The data was split 80/20 into training and testing sets, stratified by customer status.
   - Min-Max scaling was fitted on the training data only and then applied to the test data, so that no information from the test set leaks into training.

### 5. SMOTE
   - The Joined class makes up only about 6% of customers. SMOTE (Synthetic Minority Over-sampling Technique) was applied to the training set to balance all three classes at 3,776 customers each.

## Exploratory Data Analysis
The exploratory analysis includes distributions of key features, churn breakdowns by service features, age distribution by customer status, a correlation heatmap and box plots of numerical features.

Comparing customer status across contract type, payment method, internet type and internet service shows that month-to-month customers churn far more than those on one- or two-year contracts, and that fiber optic customers have the highest churn of any internet type.

## Algorithms Used
Each algorithm was first trained with default settings and then tuned using GridSearchCV.

1. **Logistic Regression:**
   - A linear model that estimates the probability of each class. Tuned for regularization strength and solver.

2. **Decision Tree:**
   - Splits the data into a tree of decision rules. Tuned for maximum depth, minimum samples per split and leaf, and split criterion.

3. **Random Forest:**
   - An ensemble of decision trees trained on random subsets of the data. Tuned for the number of trees, depth and split settings.

4. **Gradient Boosting:**
   - Builds trees one after another, with each tree correcting the errors of the previous ones. Tuned for the number of estimators, learning rate and depth.

5. **Naive Bayes:**
   - A probabilistic classifier based on Bayes' theorem. Tuned for variance smoothing.

6. **K-Nearest Neighbors (KNN):**
   - Classifies a customer based on the most similar customers in the training data. Tuned for the number of neighbors, weighting and distance metric.

7. **CatBoost:**
   - A gradient boosting library known for strong performance with little tuning. Tuned for depth, iterations, learning rate and L2 regularization.

## Ensemble Method
After tuning, all seven models were combined into a **soft-voting classifier**. Instead of each model casting a single vote, soft voting averages the predicted probabilities of every model and selects the class with the highest average probability. This allows more confident models to have a stronger influence on the final prediction.

## Model Comparison
All models were evaluated on the same held-out test set of 1,409 customers. Along with accuracy, the comparison focuses on **Churned recall** (how many actual churners the model caught) and **Churned precision** (how many flagged customers actually churned), as these matter most to a retention team.

| Model | Accuracy | Macro F1 | Churned Recall | Churned Precision |
|---|---|---|---|---|
| **CatBoost (tuned)** | **83.8%** | **0.788** | **73.8%** | **68.0%** |
| Gradient Boosting (tuned) | 83.3% | 0.777 | 71.9% | 67.4% |
| Random Forest (tuned) | 83.1% | 0.771 | 71.1% | 67.3% |
| Voting Ensemble (soft) | 82.5% | 0.770 | 73.8% | 64.9% |
| Decision Tree | 78.5% | 0.707 | 66.8% | 58.3% |
| Logistic Regression (tuned) | 77.2% | 0.698 | 71.1% | 57.7% |
| Naive Bayes | 74.4% | 0.658 | 60.4% | 54.2% |
| KNN (tuned) | 69.3% | 0.605 | 68.2% | 51.4% |

The tuned CatBoost model achieved the best overall performance. Its most important features were tenure in months, age, number of referrals, monthly charge and average monthly long distance charges.

## Project Conclusion
In conclusion, this project developed a complete machine learning pipeline for predicting customer churn in the telecom industry. By keeping all customers in the analysis, preventing data leakage through careful scaling, and balancing the classes with SMOTE, the models were trained on clean and representative data. The **tuned CatBoost model** delivered the best results with **83.8% accuracy**, correctly identifying about 3 out of every 4 customers who churned.

### Key Drivers of Churn:
  - **Tenure:** The most important feature in every tree-based model. Churned customers stayed for 18 months on average, compared with 41 months for customers who stayed.
  - **Contract Type:** 46% of month-to-month customers churned, compared with 11% on one-year contracts and under 3% on two-year contracts.
  - **Internet Type:** Fiber optic customers had the highest churn rate at 41%, compared with 26% for cable and 19% for DSL.
  - **Referrals:** Customers who referred at least one person churned at 19%, compared with 33% for those who made no referrals.
  - **Monthly Charge and Age** also ranked among the top features.

### Business Recommendations:
  - Offer incentives to move month-to-month customers onto one- or two-year contracts.
  - Focus retention efforts on customers in their first year, when churn risk is highest.
  - Investigate the high churn among fiber optic customers, which may point to pricing, reliability or competition issues.
  - Encourage referrals, since customers who refer others are much more likely to stay.

### Limitations:
  - The Joined class is largely defined by very short tenure (1.7 months on average), which makes it easy for the model to separate.
  - A churned precision of 68% means that about 1 in 3 customers flagged as likely to churn would not actually have churned.
  - Each model was tuned on a limited hyperparameter grid.

### Suggestions for Improvement:
  - Build a two-class model (churned vs. stayed) for comparison.
  - Adjust the decision threshold to balance recall and precision based on the cost of a retention offer.
  - Use SHAP values to explain individual predictions.

### Real-world Impact:
  - The model can be used to score existing customers each month and pass the highest-risk customers to a retention team.
  - Targeting retention efforts at the right customers reduces wasted spending on customers who were never going to leave.
  - Inaccurate predictions could lead to unnecessary discounts for loyal customers or missed opportunities to retain at-risk ones.

## License
![License](https://img.shields.io/badge/license-MIT-blue)

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
