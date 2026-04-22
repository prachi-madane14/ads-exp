#Experiment 4  –  Explore data visualization techniques on a given dataset
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# -------------------------------
# Load Dataset
# -------------------------------
# If using CSV file
df = pd.read_csv("tips.csv")

# OR if using seaborn built-in dataset
# df = sns.load_dataset("tips")

print(df.head())

# -------------------------------
# 1. Histogram (Distribution)
# -------------------------------
plt.figure()
sns.histplot(df['total_bill'], kde=True)
plt.title("Distribution of Total Bill")
plt.xlabel("Total Bill")
plt.ylabel("Frequency")
plt.show()

# -------------------------------
# 2. Boxplot (Outliers)
# -------------------------------
plt.figure()
sns.boxplot(x=df['total_bill'])
plt.title("Boxplot of Total Bill")
plt.show()

# -------------------------------
# 3. Scatter Plot (Relationship)
# -------------------------------
plt.figure()
sns.scatterplot(x='total_bill', y='tip', data=df)
plt.title("Total Bill vs Tip")
plt.xlabel("Total Bill")
plt.ylabel("Tip")
plt.show()

# -------------------------------
# 4. Bar Plot (Category vs Value)
# -------------------------------
plt.figure()
sns.barplot(x='day', y='total_bill', data=df)
plt.title("Average Total Bill per Day")
plt.show()



# -------------------------------
# 5. Heatmap (Correlation)
# -------------------------------
plt.figure()
corr = df[['total_bill', 'tip', 'size']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()


