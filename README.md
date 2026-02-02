Here it is **exactly as requested**, in one clean **Markdown block** so you can copy–paste into your `README.md` 👇

````markdown
# Smoking Prediction Using Machine Learning

## Project Overview

This project builds machine learning models to predict whether a person is a **smoker or non-smoker** using health, biometric, and blood test data.

The dataset contains physiological features such as:

* Body measurements
* Blood pressure
* Blood sugar & cholesterol
* Liver enzymes
* Vision, hearing, dental, and urine indicators

The goal is to learn hidden patterns that correlate with smoking behavior.

---

## Dataset

**File:** `smoking.csv`

### Target

* **smoking**
  * `0` → Non-smoker
  * `1` → Smoker

---

## Preprocessing

### Columns Removed

* `ID`
* `oral`
* `weight(kg)` *(high multicollinearity)*

### Categorical Encoding

* `gender`: F → 0, M → 1
* `tartar`: N → 0, Y → 1

---

## Steps Performed

### 1. Load Data

```python
df = pd.read_csv("smoking.csv")
````

### 2. Basic EDA

```python
df.info()
df.describe()
df.isnull().sum()
```

### 3. Drop Irrelevant & Redundant Columns

```python
df = df.drop(columns=["oral", "ID", "weight(kg)"])
```

### 4. Encode Categorical Values

```python
df["gender"] = df["gender"].map({"F": 0, "M": 1})
df["tartar"] = df["tartar"].map({"N": 0, "Y": 1})
```

---

## Model Pipeline

### Split Features and Target

```python
X = df.drop(columns=["smoking"])
y = df["smoking"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

---

## Models Used

### 1. Logistic Regression

* Baseline linear classifier
* Interpretable coefficients

### 2. Random Forest Classifier

* Non-linear model
* Captures feature interactions

### 3. XGBoost Classifier

* Gradient boosting
* Best performance
* Handles noise and imbalance well

---

## Libraries

* pandas
* numpy
* matplotlib
* scikit-learn
* xgboost

---

## Results

* Logistic Regression gives a strong baseline
* Random Forest improves non-linear learning
* XGBoost provides the **best accuracy and robustness**

```
```
