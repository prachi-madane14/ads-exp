# Experiment 02: Data Cleaning

# -------------------------------
# Import libraries
# -------------------------------
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder

# -------------------------------
# Step 1: Create Dataset
# -------------------------------
data = {
    "Country": ["France","Spain","Germany","Spain","Germany","France","Spain","France","Germany","France"],
    "Age": [44,27,30,38,40,np.nan,35,48,50,37],
    "Salary": [72000,48000,54000,61000,np.nan,58000,52000,79000,83000,67000],
    "Purchased": ["No","Yes","No","No","Yes","Yes","No","Yes","No","Yes"]
}

df = pd.DataFrame(data)

print("\n ORIGINAL DATASET:\n")
print(df)

# -------------------------------
# Step 2: Remove duplicates (if any)
# -------------------------------
df = df.drop_duplicates()

print("\n AFTER REMOVING DUPLICATES:\n")
print(df)

# -------------------------------
# Step 3: Handle Missing Values
# -------------------------------

# Numeric columns
num_cols = ["Age", "Salary"]

num_imputer = SimpleImputer(strategy="mean")
df[num_cols] = num_imputer.fit_transform(df[num_cols])

# Categorical column (Country already clean, but safe handling)
cat_imputer = SimpleImputer(strategy="most_frequent")
df[["Country"]] = cat_imputer.fit_transform(df[["Country"]])

print("\n AFTER MISSING VALUE TREATMENT:\n")
print(df)

# -------------------------------
# Step 4: Encode categorical variables
# -------------------------------
le_country = LabelEncoder()
le_purchased = LabelEncoder()

df["Country"] = le_country.fit_transform(df["Country"])
df["Purchased"] = le_purchased.fit_transform(df["Purchased"])

print("\n AFTER LABEL ENCODING:\n")
print(df)

# -------------------------------
# FINAL CLEANED DATA
# -------------------------------
print("\n FINAL CLEANED DATASET:\n")
print(df)