
# Customer Churn Prediction using Machine Learning

## Project Overview
This project predicts whether a telecom customer is likely to leave the company (Churn) or continue using its services (Stay).

The project uses Python and Machine Learning algorithms to analyze customer information and predict customer churn.

## Dataset Description
- Contains 7,043 customer records and 21 columns.
- Synthetic practice dataset created for this project.
- Includes customer information, service details, contract types, and charges.
- Target column: Churn
  - No = Customer stays
  - Yes = Customer leaves

## Data Preprocessing
- Handled missing values in TotalCharges.
- Checked for duplicate records.
- Removed the unnecessary customerID column.
- Converted categorical variables using One-Hot Encoding.
- Converted target values into numerical values:
  - No = 0
  - Yes = 1
- Split the dataset into training and testing sets.
- Applied StandardScaler to numerical features.

## Exploratory Data Analysis (EDA)
- Analyzed customer churn distribution.
- Compared customer tenure and monthly charges.
- Analyzed churn across contract types.
- Examined churn patterns across payment methods and internet services.

## Machine Learning Models
The following models were trained and evaluated:

1. Logistic Regression
2. Balanced Logistic Regression
3. Random Forest Classifier
4. Tuned Random Forest Classifier

## Model Performance Comparison

| Model | Accuracy | Churn Recall | Churn F1-Score |
|---|---:|---:|---:|
| Logistic Regression | 91.70% | 2% | 3% |
| Balanced Logistic Regression | 71% | 78% | 31% |
| Random Forest | 91% | 2% | 3% |
| Tuned Random Forest | 84% | 37% | 28% |

Balanced Logistic Regression achieved the highest churn recall (78%) among the tested models.

## Model Deployment
- Saved the trained model using Joblib.
- Developed a web application using Streamlit.
- Users can enter customer details.
- The application predicts whether a customer is likely to leave or stay.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- VS Code

## Project Files
- customer_churn.py – Machine learning implementation.
- Customer_Churn_Practice_Dataset.csv – Synthetic dataset.
- customer_churn_model.pkl – Saved model and preprocessing artifacts.
- app.py – Streamlit application.
- README.md – Project documentation.

## How to Run the Project

1. Install the required libraries:

   pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib

2. Run the Streamlit application:

   python -m streamlit run app.py

3. Open the local URL displayed in the terminal.

4. Enter customer details and click Predict Churn.

## Conclusion
This project demonstrates an end-to-end machine learning workflow, including data preprocessing, exploratory data analysis, model training, evaluation, model saving, and deployment using Streamlit.

The project uses synthetic practice data, so the results are for learning and demonstration purposes only.
