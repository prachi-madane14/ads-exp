#Experiment 2  –  Apply data cleaning techniques by cleaning the given dataset by handling missing values, duplicates, inconsistencies, outliers, and standardizing formats for better data quality
import pandas as pd
import numpy as np

# Create dataset
data = {
    "ID": [1,2,3,4,5,6,6,7,8,9,10],
    "Name": ["Alice","Bob","Charlie","David","Eve","Frank","Frank","Grace","Henry",None,"Ivy"],
    "Age": [25,30,None,40,22,35,35,29,50,31,-5],
    "Gender": ["Female","Male","M","Male","Female","F","Male","F","Male","Unknown","Female"],
    "Salary": [50000,60000,70000,None,55000,72000,72000,49000,80000,57000,52000],
    "Joining_Date": ["2021-06-01","2020-07-15","2019/08/20","2022-05-30","01-01-2018",
                     "2017-03-22","2017-03-22",None,"2016-12-11","2023-02-05","2015-09-27"],
    "Department": ["HR","IT","HR","Finance","IT","IT","IT","HR","Finance","Unknown","HR"]
}

df = pd.DataFrame(data)

# -------------------------------
# 1. Remove duplicate IDs
# -------------------------------
df = df.drop_duplicates(subset='ID', keep='first').reset_index(drop=True)

# -------------------------------
# 2. Handle missing values
# -------------------------------
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Salary'] = df['Salary'].fillna(df['Salary'].mean())
df['Name'] = df['Name'].fillna("Unknown")

# -------------------------------
# 3. Fix Gender column
# -------------------------------
df['Gender'] = df['Gender'].replace({'M': 'Male', 'F': 'Female'})
df['Gender'] = df['Gender'].replace("Unknown", np.nan)
df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])

# -------------------------------
# 4. Fix invalid Age
# -------------------------------
df.loc[df['Age'] < 0, 'Age'] = df['Age'].median()

# -------------------------------
# 5. Fix Date format properly
# -------------------------------
# ✅ Convert date (modern way)
df['Joining_Date'] = pd.to_datetime(df['Joining_Date'], errors='coerce')

# ✅ Fill missing dates (modern way)
df['Joining_Date'] = df['Joining_Date'].ffill()
# -------------------------------
# 6. Handle Department
# -------------------------------
df['Department'] = df['Department'].replace("Unknown", np.nan)
df['Department'] = df['Department'].fillna(df['Department'].mode()[0])

# -------------------------------
# FINAL CLEANED DATA
# -------------------------------
print("\nFinal Cleaned Data:\n", df)