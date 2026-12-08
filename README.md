# Customer Churn Prediction – Machine Learning Project

## Project Overview

Customer churn is a major challenge for businesses because losing existing customers can affect revenue and business growth. This project uses Machine Learning techniques to analyse customer information and predict whether a customer is likely to leave the company or continue using its services.

The main objective is to identify customer churn patterns, understand important factors associated with customer decisions, and build a classification model that can help businesses improve customer retention.

## Dataset Information

- **Dataset:** G. Manideep - Churn_Modelling.csv
- **Total Records:** 10,000
- **Original Features:** 14
- **Target Variable:** Exited

### Target Variable

- `0` – Customer stays with the company.
- `1` – Customer leaves the company.

The dataset contains customer details such as credit score, geography, gender, age, tenure, balance, number of products, active membership and estimated salary.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- SciPy
- NLTK
- Jupyter Notebook

## Project Workflow

### 1. Data Understanding
- Loaded and explored the dataset.
- Checked dataset dimensions, data types and statistical information.
- Identified the target variable.

### 2. Data Cleaning and Wrangling
- Checked for missing values and duplicate records.
- Removed unnecessary identifier columns.
- Applied One-Hot Encoding to categorical features.
- Identified outliers using the IQR method.

### 3. Exploratory Data Analysis (EDA)

Created 15 visualizations to understand customer behaviour and churn patterns, including:

- Count plots
- Box plots
- Scatter plots
- Histograms
- Correlation heatmap
- Pair plot

### 4. Hypothesis Testing

Performed three statistical tests:

- Age and customer churn – Independent Samples T-test.
- Active membership and customer churn – Chi-Square test.
- Geography and customer churn – Chi-Square test.

The results showed statistically significant differences or relationships in all three tests.

### 5. Feature Engineering and Preprocessing

- Separated input features and target variable.
- Applied feature selection using SelectKBest and Mutual Information.
- Applied StandardScaler to selected numerical features.
- Performed Principal Component Analysis (PCA) for dimensionality reduction exploration.
- Split the dataset into training and testing sets using an 80:20 ratio.
- Applied SMOTE to handle class imbalance in the training data.

### 6. Machine Learning Models

Implemented and evaluated the following classification algorithms:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

Also performed:

- Cross-validation
- Hyperparameter tuning using GridSearchCV
- Model evaluation using Accuracy, Precision, Recall and F1-score.

### 7. Model Evaluation

The baseline Random Forest model achieved the following reported results:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 81.45% |
| Precision | 53.98% |
| Recall | 59.95% |
| F1-Score | 56.81% |

Random Forest performed better than the baseline Decision Tree model based on the reported evaluation results.

### 8. Model Saving and Loading

Used Python's Pickle module to save and load the trained machine learning model.

**Model File:** `customer_churn_model.pkl`

## Key Findings

- Customer age is significantly associated with churn.
- Active membership has a significant relationship with customer churn.
- Churn patterns differ across geographical locations.
- SMOTE was used to balance the training dataset.
- The baseline Random Forest model achieved 81.45% accuracy.

## Project Structure

```text
project_sysintelli/
│
├── customer_churn_model.pkl
├── G. Manideep - Churn_Modelling.csv
├── Project_Sysintelli.ipynb
└── README.md
```

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/Manideep685/project_sysintelli.git
```

### 2. Navigate to the Project Folder

```bash
cd project_sysintelli
```

### 3. Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn scipy nltk
```

### 4. Open Jupyter Notebook

```bash
jupyter notebook
```

### 5. Run the Project

Open `Project_Sysintelli.ipynb` and execute the notebook cells in order.

## Future Improvements

- Improve model performance through additional feature engineering.
- Experiment with advanced classification algorithms.
- Develop a web application for customer churn prediction.
- Test the model with additional customer records.

## Conclusion

This project demonstrates how Machine Learning can be used to analyse customer behaviour and predict customer churn. Through data preprocessing, exploratory data analysis, hypothesis testing, feature selection and classification algorithms, I developed a customer churn prediction model.

The project helped me gain practical experience in Python, data analysis, statistical testing and Machine Learning model development.

## Author

**Manideep Gopishetti**
