import pandas as pd


df = pd.read_csv("house_price_regression_dataset.csv")


print(df.head(10))
df.info()

print("\nSummary of the data:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())
print("Dataset shape:", df.shape)



X = df.drop("House_Price", axis=1)
y = df["House_Price"]

print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())



from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)



from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

print("\nLinear Regression model trained successfully.")



y_pred = model.predict(X_test)

print("\nFirst 10 predicted prices:")
print(y_pred[:10])

print("\nFirst 10 actual prices:")
print(y_test.head(10).values)



from sklearn.metrics import mean_squared_error, r2_score

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)



new_house = pd.DataFrame([{
    "Square_Footage": 2995,
    "Num_Bedrooms": 3,
    "Num_Bathrooms": 2,
    "Year_Built": 2015,
    "Lot_Size": 3.0,
    "Garage_Size": 1,
    "Neighborhood_Quality": 7
}])

predicted_price = model.predict(new_house)

print("\nPredicted price for the new house:", predicted_price[0])


