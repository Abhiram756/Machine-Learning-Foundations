# Titanic Survival Prediction using Logistic Regression

## 📌 Project Overview

This project implements a **Logistic Regression** machine learning model to predict whether a passenger survived the Titanic disaster based on passenger and travel-related information.

The project was completed as part of a machine learning practice assignment to understand the complete workflow of a supervised classification problem, including data inspection, preprocessing, feature encoding, scaling, model training, prediction, and evaluation.

---

## 🎯 Assignment Objective

> **Train a Logistic Regression model on the Titanic dataset for survival prediction.**

The model learns patterns from passenger information and predicts the survival outcome for previously unseen passengers.

---

## 📊 Dataset

The project uses the Titanic passenger dataset.

The original dataset contains information such as:

- Passenger class
- Sex
- Age
- Number of siblings/spouses aboard
- Number of parents/children aboard
- Fare
- Port of embarkation
- Survival status

### Target Variable

| Variable | Description |
|---|---|
| `Survived` | Passenger survival outcome |

Where:

- `0` = Did not survive
- `1` = Survived

---

## 🔍 Data Inspection

Before building the model, the dataset was inspected using Pandas.

The following checks were performed:

- First few records using `head()`
- Dataset structure using `info()`
- Statistical summary using `describe()`
- Missing-value analysis using `isnull().sum()`
- Duplicate-row checking using `duplicated().sum()`
- Dataset dimensions using `shape`
- Data type inspection using `dtypes`

---

## 🧹 Data Preprocessing

Several preprocessing steps were performed before training the model.

### 1. Removing Unnecessary Columns

The following columns were removed:

```python
df = df.drop(
    ["PassengerId", "Name", "Ticket", "Cabin"],
    axis=1
)