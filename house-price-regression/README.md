# House Price Prediction using Linear Regression

## 📌 Project Overview

This project implements a **Linear Regression** machine learning model to predict house prices based on different property characteristics.

The project was completed as part of a machine learning practice assignment to understand the complete workflow of a supervised regression problem — from loading and inspecting the dataset to training, evaluating, and using the model for new predictions.

---

## 🎯 Assignment Objective

> **Build a Linear Regression model on a housing dataset to predict house prices.**

The model learns the relationship between house features and their corresponding prices and uses that relationship to predict the price of previously unseen houses.

---

## 📊 Dataset

The dataset contains **1,000 house records** and **8 columns**.

### Features

| Feature | Description |
|---|---|
| `Square_Footage` | Total area of the house |
| `Num_Bedrooms` | Number of bedrooms |
| `Num_Bathrooms` | Number of bathrooms |
| `Year_Built` | Year the house was built |
| `Lot_Size` | Size of the property lot |
| `Garage_Size` | Garage capacity |
| `Neighborhood_Quality` | Quality rating of the neighborhood |

### Target

| Target | Description |
|---|---|
| `House_Price` | Price of the house |

---

## 🔍 Dataset Inspection

Before training the model, the dataset was inspected using:

- `head()` to view sample records
- `info()` to understand columns and data types
- `describe()` for statistical analysis
- `isnull().sum()` to check missing values
- `duplicated().sum()` to check duplicate records
- `shape` to determine the number of rows and columns

### Dataset Summary

- **Records:** 1,000
- **Features:** 7
- **Target:** 1
- **Missing values:** 0
- **Duplicate rows:** 0

The dataset was therefore suitable for model training without requiring missing-value imputation.

---

## 🧹 Data Preparation

The target variable was separated from the input features.

```python
X = df.drop("House_Price", axis=1)
y = df["House_Price"]