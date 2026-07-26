import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


df = pd.read_csv('heart.csv')
 
# print(df.info())
missing_value = df.isnull() | df.isin(["N/A", "?", "Unknown"])
# print(missing_value.sum())

# Relationship between cp and target
print(df.groupby("cp")["target"].value_counts())

# Average thalach by target
print(df.groupby("target")["thalach"].mean())

# Cross-tabulation
print(pd.crosstab(df["cp"], df["target"]))

sns.boxplot(x="target", y="thalach", data=df)
plt.title("Max Heart Rate vs Target")
plt.xlabel("Heart Rate")
plt.ylabel("Target")
plt.show()

sns.countplot(x="cp", hue="target", data=df)
plt.title("Chest Pain Type vs Target")
plt.xlabel("Chest Pain")
plt.ylabel("Target")
plt.show()


# Select numeric columns to scale
numeric_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]

#  Normalization (Min-Max scaling)
minmax_scaler = MinMaxScaler()
df_normalized = df.copy()
df_normalized[numeric_cols] = minmax_scaler.fit_transform(df[numeric_cols])

# print(df_normalized[numeric_cols].head())

# Separate features (X) and target (y)
x = df_normalized.drop("target", axis=1)
y = df_normalized["target"]

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)
# print("Train shape:", X_train.shape, y_train.shape)
# print("Test shape:", X_test.shape, y_test.shape)

# Range of C values (inverse of regularization strength)
C_values = np.logspace(-3, 3, 10)  # from 0.001 to 1000
train_scores, test_scores = [], []

for c in C_values:
    clf = LogisticRegression(C=c, max_iter=1000, random_state=42)
    clf.fit(X_train, y_train)
    train_scores.append(accuracy_score(y_train, clf.predict(X_train)))
    test_scores.append(accuracy_score(y_test, clf.predict(X_test)))

# Plot results
plt.figure(figsize=(8, 5))
plt.plot(C_values, train_scores, marker='o', label='Training Accuracy', color='#1E2761')
plt.plot(C_values, test_scores, marker='o', label='Test Accuracy', color='#F2A541')
plt.xscale('log')  # log scale for C
plt.xlabel('Regularization Strength (C) →')
plt.ylabel('Accuracy')
plt.title('Train vs Test Accuracy by Regularization Strength (Logistic Regression)')
plt.legend()
plt.tight_layout()
# plt.show()

# Best C value
best_C = C_values[np.argmax(test_scores)]
print(f"Best test accuracy achieved at C = {best_C}, test accuracy = {max(test_scores):.3f}")


# Initialize Logistic Regression model
log_reg = LogisticRegression(max_iter=46)

# Train the model
log_reg.fit(X_train, y_train)

train_acc_log = accuracy_score(y_train, log_reg.predict(X_train))
test_acc_log = accuracy_score(y_test, log_reg.predict(X_test))

# Evaluate performance
print("train accuracy", train_acc_log)
print("test accuracy", test_acc_log)
print("\nClassification Report:\n", classification_report(y_test, log_reg.predict(X_test) ))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, log_reg.predict(X_test)))






