import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Step 1: Load datasets
# -----------------------------
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

print("Training data shape:", train.shape)
print("Test data shape:", test.shape)

# check data type
print(train.columns)
print(train.dtypes)

# check missing values
# print(train.isnull().sum())
# print(test.isnull().sum())

# summary statistic
# print(train.describe())

# explore catagory
# categorical_cols = train.select_dtypes(include=['object']).columns
# for col in categorical_cols:
#     print(train[col].value_counts())

# explore taget distribution
# target_col = 'result'  # replace with your actual target column
# print(train[target_col].value_counts(normalize=True))\


# Histogram for numeric columns
# train.hist(figsize=(12, 10))
# plt.show()

# Count plot for target
# sns.countplot(x=target_col, data=train)
# plt.show()


# -----------------------------
# Step 2: Handle missing values
# -----------------------------
train = train.fillna(-999)
test = test.fillna(-999)

# -----------------------------
# Step 3: Encode categorical columns safely
# -----------------------------
categorical_cols = train.select_dtypes(include=['object']).columns

for col in categorical_cols:
    combined = pd.concat([train[col], test[col]], axis=0).astype(str)
    codes, uniques = pd.factorize(combined)
    train[col] = codes[:len(train)]
    test[col] = codes[len(train):]

# -----------------------------
# Step 4: Prepare features and target
# -----------------------------
# Replace 'target' with your actual target column name
X_train = train.drop('result', axis=1)
y_train = train['result']

# -----------------------------
# Step 5: Train Random Forest model
# -----------------------------
model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# Step 6: Make predictions
# -----------------------------
predictions = model.predict(test)

# -----------------------------
# Step 7: Save predictions
# -----------------------------
# Replace 'id' with your actual ID column name in test.csv
submission = pd.DataFrame({
    'id': test['id'],
    'target': predictions
})
submission.to_csv('submission.csv', index=False)

print("✅ Predictions saved to submission.csv")
