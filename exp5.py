#Experiment 5  –  Use SMOTE technique to generate synthetic data on the given dataset and evaluate the performance
# # -------------------------------
# 1. Import Libraries
# -------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from imblearn.over_sampling import SMOTE

# -------------------------------
# 2. Load Dataset
# -------------------------------
df = pd.read_excel("exp5.xlsx") 

print("\n ORIGINAL DATA \n")
print(df.head())

# -------------------------------
# 3. Handle Missing Values (IMPORTANT)
# -------------------------------
df['GRE'] = df['GRE'].fillna(df['GRE'].mean())
df['GPA'] = df['GPA'].fillna(df['GPA'].mean())
df['RANK'] = df['RANK'].fillna(df['RANK'].mode()[0])

# -------------------------------
# 4. Encode if any categorical data exists
# (safe step for future datasets)
# -------------------------------
le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])

# -------------------------------
# 5. Features & Target
# -------------------------------
X = df.drop("Admit", axis=1)
y = df["Admit"]

# -------------------------------
# 6. BEFORE SMOTE - Class Distribution
# -------------------------------
print("\n Class Distribution BEFORE SMOTE:\n")
print(y.value_counts())

plt.figure()
y.value_counts().plot(kind='bar')
plt.title("Before SMOTE")
plt.xlabel("Class")
plt.ylabel("Count")
plt.show()

# -------------------------------
# 7. Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# 8. MODEL BEFORE SMOTE
# -------------------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

acc_before = accuracy_score(y_test, y_pred)

print("\n BEFORE SMOTE RESULTS ")
print("Accuracy:", acc_before)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# -------------------------------
# 9. APPLY SMOTE
# -------------------------------
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print("\n Class Distribution AFTER SMOTE:\n")
print(pd.Series(y_train_sm).value_counts())

plt.figure()
pd.Series(y_train_sm).value_counts().plot(kind='bar')
plt.title("After SMOTE")
plt.xlabel("Class")
plt.ylabel("Count")
plt.show()

# -------------------------------
# 10. MODEL AFTER SMOTE
# -------------------------------
model_sm = RandomForestClassifier(random_state=42)
model_sm.fit(X_train_sm, y_train_sm)

y_pred_sm = model_sm.predict(X_test)

acc_after = accuracy_score(y_test, y_pred_sm)

print("\n AFTER SMOTE RESULTS ")
print("Accuracy:", acc_after)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_sm))
print("Classification Report:\n", classification_report(y_test, y_pred_sm))

# -------------------------------
# 11. ACCURACY COMPARISON
# -------------------------------
plt.figure()
plt.bar(["Before SMOTE", "After SMOTE"], [acc_before, acc_after])
plt.title("Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()