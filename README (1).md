# Telco Customer Churn Prediction

A machine learning project to predict whether a telecom customer will churn (leave) using Logistic Regression and Random Forest classifiers.

---

## Overview

Customer churn is one of the biggest challenges in the telecom industry. Losing a customer costs 5–10x more than retaining one. This project builds a binary classification model to identify customers at risk of churning, enabling proactive retention strategies.

**Task:** Binary classification — Churn (Yes) vs No Churn (No)  
**Best Model:** Random Forest Classifier  
**Framework:** scikit-learn, pandas, Python  

---

## Results

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Logistic Regression | ~80% | ~0.84 |
| Random Forest | ~82% | ~0.86 |

---

## Dataset

[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — Kaggle

- 7,043 customers
- 21 features including tenure, monthly charges, contract type, internet service
- Target: Churn (Yes/No)

---

## Key Findings

- Customers with **month-to-month contracts** churn at 3x the rate of annual contract customers
- **High monthly charges** combined with **short tenure** is the strongest churn signal
- Customers without **tech support** or **online security** churn significantly more
- **Fiber optic** internet customers churn more than DSL customers

---

## Project Structure

```
telco-churn-prediction/
├── churn_prediction.py        ← Main ML pipeline
├── requirements.txt           ← Dependencies
├── README.md                  ← Project documentation
└── WA_Fn-UseC_-Telco-Customer-Churn.csv  ← Dataset (download from Kaggle)
```

---

## How to Run

**1. Clone the repository**
```bash
git clone https://github.com/ChennupatiAnandini/telco-churn-prediction.git
cd telco-churn-prediction
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Download the dataset**

Download from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place in the project folder.

**4. Run the pipeline**
```bash
python churn_prediction.py
```

---

## Pipeline Steps

1. **Load data** — read CSV, check churn rate
2. **Clean & preprocess** — handle missing values, encode categoricals
3. **EDA** — visualize churn distribution, tenure, monthly charges
4. **Feature engineering** — avg spend per month, high value customer flag
5. **Train models** — Logistic Regression and Random Forest
6. **Evaluate** — accuracy, ROC-AUC, classification report, feature importance

---

## Technologies Used

- Python 3.9+
- pandas
- NumPy
- scikit-learn
- matplotlib
- seaborn

---

## Author

**Anandini Chennupati**  
Master of Science, Data Science — University of North Texas  
[LinkedIn](https://linkedin.com/in/your-profile) | [GitHub](https://github.com/ChennupatiAnandini)
