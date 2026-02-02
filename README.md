# Smoking Prediction Using Machine Learning

## Project Overview
This project builds machine learning models to predict whether a person is a **smoker or non-smoker** using health, biometric, and blood test data. The goal is to identify hidden patterns in physiological data that correlate with smoking behavior.

The dataset contains features such as:
* **Body measurements:** Height, waist circumference, etc.
* **Blood pressure:** Systolic and diastolic.
* **Blood chemistry:** Sugar, cholesterol (HDL, LDL, Triglycerides).
* **Liver function:** AST, ALT, GGT.
* **Sensory/Other:** Vision, hearing, dental (tartar), and urine indicators.

---

## Dataset

**File:** `smoking.csv`

### Target Variable
* **`smoking`**
    * `0` → Non-smoker
    * `1` → Smoker

---

## Preprocessing Logic

### Feature Engineering
To improve model stability and reduce noise, the following steps were taken:
* **Columns Removed:**
    * `ID`: Unique identifier with no predictive power.
    * `oral`: Dropped due to zero variance (constant value).
    * `weight(kg)`: Removed to mitigate **high multicollinearity** with height and BMI indicators.

### Categorical Encoding
* **gender:** `F` → 0, `M` → 1
* **tartar:** `N` → 0, `Y` → 1

---

## Implementation Steps (Python)

### 1. Libraries and Data Loading
```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load the dataset
df = pd.read_csv("smoking.csv")

# Models Used
# 1. Logistic Regression
Baseline linear classifier
Interpretable coefficients
# 2. Random Forest Classifier
Non-linear model
Captures feature interactions
# 3. XGBoost Classifier
Gradient boosting
Best performance
Handles noise and imbalance well
