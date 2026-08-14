import pandas as pd

df = pd.read_csv("titanic prediction/Titanic-Dataset.csv")

print(df.head(10))

print("\nDataset information:")
df.info()

print("\nSummary:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nDataset shape:", df.shape)

print("\nData types:")
print(df.dtypes)

print("\nMissing values in each column:")
print(df.isnull().sum())

df = df.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1)
print("\nColumns after dropping unnecessary ones:")
print(df.head())

print("\nMissing values after dropping columns:")
print(df.isnull().sum())

print("\nMissing values after dropping columns:")
print(df.isnull().sum())

df["Age"] = df["Age"].fillna(df["Age"].median())

df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

print("\nMissing values after filling:")
print(df.isnull().sum())

print("\nData types after filling missing values:")
print(df.dtypes)

# Encode Sex
df["Sex"] = df["Sex"].map({
    "male": 0,
    "female": 1
})


df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

print("\nData after encoding:")
print(df.head())

print("\nData types after encoding:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())



x = df.drop("Survived", axis=1)
y = df["Survived"]



from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)



from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)



from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

model.fit(x_train, y_train)



y_pred = model.predict(x_test)



from sklearn.metrics import accuracy_score, confusion_matrix

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)
