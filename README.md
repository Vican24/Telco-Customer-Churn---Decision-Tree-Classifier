# Telco Customer Churn Prediction

## Project Overview
This project uses Machine Learning to predict customer churn in a telecommunications company. A Decision Tree Classifier was developed to identify customers who are likely to discontinue their services.

The goal is to help telecom companies identify potential churners early and develop customer retention strategies.

## Business Problem
Customer churn is a major challenge for telecommunications companies. Losing customers affects revenue and business growth.

The objective of this project is to predict whether a customer will leave or remain with the company based on their demographic information, subscription details, internet services, contract type and billing information.

## Dataset
The dataset contains **7,043 customer records and 21 columns**.

The target variable is `Churn`:
- `Yes`: Customer left the company.
- `No`: Customer remained with the company.

## Technologies and Libraries
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook
- Joblib

## Project Workflow

### 1. Exploratory Data Analysis (EDA)
- Examined dataset structure and data types.
- Analysed target distribution.
- Investigated customer tenure and monthly charges.
- Explored churn rates across contract types, internet services and payment methods.
- Created visualizations using Matplotlib.

### 2. Data Cleaning
- Checked for missing values and duplicates.
- Identified 11 empty values in `TotalCharges`.
- Replaced the empty values with zero based on customers having zero tenure.
- Converted `TotalCharges` to numerical format.
- Dropped `customerID` from the model features.

### 3. Data Preprocessing
- Separated features and target.
- Split data into training and testing sets.
- Identified numerical and categorical columns.
- Applied One-Hot Encoding to categorical features.
- Combined numerical and encoded categorical features.

### 4. Model Development
- Trained a baseline Decision Tree Classifier.
- Evaluated its performance.
- Used GridSearchCV with 5-fold cross-validation to tune hyperparameters.
- Optimized the model using Recall as the scoring metric.

### 5. Model Evaluation

The tuned Decision Tree achieved the following results on the test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 73.95% |
| Precision | 48.40% |
| Recall | 82.47% |
| F1-score | 61.00% |

**Confusion Matrix:**

```text
[[755 306]
 [ 61 287]]
```

Recall was prioritized because the business objective was to identify as many actual churners as possible.

### 6. Best Hyperparameters

The best hyperparameters obtained through GridSearchCV were:

```python
{
    'class_weight': 'balanced',
    'criterion': 'entropy',
    'max_depth': 5,
    'min_samples_leaf': 10,
    'min_samples_split': 2
}
```

### 7. Feature Importance

The most influential features identified by the tuned Decision Tree were:

1. Contract_Month-to-month
2. InternetService_Fiber optic
3. TotalCharges
4. tenure
5. Contract_Two year
6. MonthlyCharges

Contract type was particularly important in predicting customer churn.

## Key Findings
- Month-to-month customers had the highest churn rate.
- Customers using fiber optic internet had a relatively high churn rate.
- Electronic check users showed higher churn than other payment-method groups.
- Customers who churned had lower average tenure than customers who stayed.
- Contract type was the most important feature in the tuned Decision Tree.

## Model Saving
The trained model and preprocessing objects were saved using Joblib for future use.

Saved files include:
- `telco_churn_model.pkl`
- `telco_churn_encoder.pkl`
- `telco_churn_num_cols.pkl`
- `telco_churn_cat_cols.pkl`

## Conclusion
This project demonstrates how machine learning can be applied to customer churn prediction.

The tuned Decision Tree achieved a recall of 82.47%, successfully identifying a substantial proportion of customers who actually churned.

The findings can help telecommunications companies identify customers who may require retention efforts.

## Author
**Victor Ugwu**

- GitHub: [Vican24](https://github.com/Vican24)
- LinkedIn: [Victor Ugwu](https://www.linkedin.com/in/victor-ugwu-21a77a377)
