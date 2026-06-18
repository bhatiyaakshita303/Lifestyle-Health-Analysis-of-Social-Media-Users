import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix, mean_absolute_error

print("Lifestyle & Health Analysis of Social Media Users")


# ===============================
# STEP 1 — LOAD DATA
# ===============================

df = pd.read_csv("TY5-14.csv")

print("\nColumns in Dataset:")
print(df.columns)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())


# ===============================
# STEP 2 — IDENTIFY DATA TYPES
# ===============================

quantitative_discrete = []
quantitative_continuous = []
qualitative_nominal = []

for col in df.columns:

    if pd.api.types.is_numeric_dtype(df[col]):

        unique_vals = df[col].nunique()

        if unique_vals < 15:
            quantitative_discrete.append(col)
        else:
            quantitative_continuous.append(col)

    else:
        qualitative_nominal.append(col)

print("\nQuantitative Discrete:", quantitative_discrete)
print("Quantitative Continuous:", quantitative_continuous)
print("Qualitative Nominal:", qualitative_nominal)


# ===============================
# STEP 3 — HANDLE MISSING DATA
# ===============================

print("\nMissing Values:")
print(df.isnull().sum())

df.fillna(df.mean(numeric_only=True), inplace=True)

for col in df.select_dtypes(include="object"):
    df[col] = df[col].fillna(df[col].mode()[0])
print("Missing values handled successfully")

sns.boxplot(x=df["Avg_Daily_Usage_Hours"])
plt.title("Outlier Detection")
plt.show()

# ===============================
# STEP 4 — UNIVARIATE ANALYSIS
# ===============================

plt.hist(df["Avg_Daily_Usage_Hours"], bins=10)
plt.title("Daily Social Media Usage Distribution")
plt.xlabel("Usage Hours")
plt.ylabel("Frequency")
plt.show()

sns.boxplot(x=df["Sleep_Hours_Per_Night"])
plt.title("Sleep Hours Spread")
plt.show()


# ===============================
# STEP 5 — BIVARIATE ANALYSIS
# ===============================

plt.scatter(df["Avg_Daily_Usage_Hours"], df["Mental_Health_Score"])
plt.xlabel("Usage Hours")
plt.ylabel("Mental Health Score")
plt.title("Usage vs Mental Health")
plt.show()

corr_matrix = df.corr(numeric_only=True)
print("\nCorrelation Matrix:")
print(corr_matrix)

plt.figure(figsize=(10,7))
sns.heatmap(corr_matrix, annot=True)
plt.title("Correlation Matrix Heatmap")
plt.show()


# ===============================
# STEP 6 — MULTIVARIATE ANALYSIS
# ===============================

sns.pairplot(df, hue="Gender")
plt.show()

plt.figure(figsize=(10,7))
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Multivariate Correlation Heatmap")
plt.show()

# ===============================
# STEP 7 — SPREAD OF DATA
# ===============================

data = df["Avg_Daily_Usage_Hours"]

sns.histplot(data, kde=True)
plt.title("Distribution of Social Media Usage")
plt.show()

skewness = skew(data)
print("\nSkewness:", skewness)

mean_val = data.mean()
median_val = data.median()
std_val = data.std()
skew_val = skew(data)
kurt_val = kurtosis(data)

print("Mean:", mean_val)
print("Median:", median_val)
print("Standard Deviation:", std_val)
print("Skewness:", skew_val)
print("Kurtosis:", kurt_val)


# ===============================
# STEP 8 — REGRESSION ANALYSIS
# ===============================

cov_value = df["Avg_Daily_Usage_Hours"].cov(df["Mental_Health_Score"])
print("\nCovariance:", cov_value)

corr_value = df["Avg_Daily_Usage_Hours"].corr(df["Mental_Health_Score"])
print("Correlation:", corr_value)

X = df[["Avg_Daily_Usage_Hours"]]
y = df["Mental_Health_Score"]

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)

plt.scatter(X, y)
plt.plot(X, y_pred)
plt.xlabel("Usage Hours")
plt.ylabel("Mental Health Score")
plt.title("Simple Linear Regression")
plt.show()


# ===============================
# STEP 9 — SUPERVISED LEARNING
# ===============================

y = df["Mental_Health_Score"]

X = df[[
    "Avg_Daily_Usage_Hours",
    "Sleep_Hours_Per_Night",
    "Addicted_Score"
]]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model_multi = LinearRegression()
model_multi.fit(X_train, y_train)

print("\nMultiple Regression Score:", model_multi.score(X_test, y_test))


# ===============================
# STEP 10 — MODEL EVALUATION
# ===============================

y_pred = model_multi.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMean Squared Error:", mse)
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)


# ===============================
# STEP 11 — CLASSIFICATION MODEL
# ===============================

df["Mental_Status"] = df["Mental_Health_Score"].apply(lambda x: 1 if x >= 5 else 0)

X = df[[
    "Avg_Daily_Usage_Hours",
    "Sleep_Hours_Per_Night",
    "Addicted_Score"
]]

y = df["Mental_Status"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

pred = clf.predict(X_test)

print("\nClassification Accuracy:", accuracy_score(y_test, pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, pred))


# ===============================
# STEP 12 — DATA VISUALIZATION
# ===============================

sns.histplot(df["Mental_Health_Score"], kde=True)
plt.title("Mental Health Score Distribution")
plt.show()

sns.scatterplot(
    x="Avg_Daily_Usage_Hours",
    y="Mental_Health_Score",
    hue="Gender",
    data=df
)
plt.title("Usage vs Mental Health vs Gender")
plt.show()

print("\nPROJECT COMPLETED SUCCESSFULLY")
