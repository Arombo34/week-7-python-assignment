# analysis.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -----------------------------
# Task 1: Load and Explore Data
# -----------------------------
try:
    # Load the Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to pandas DataFrame

    print("✅ Dataset loaded successfully!\n")
    print("First 5 rows of the dataset:")
    print(df.head(), "\n")

    print("Dataset Info:")
    print(df.info(), "\n")

    print("Missing values in each column:")
    print(df.isnull().sum(), "\n")

except FileNotFoundError:
    print("❌ Dataset file not found. Please check the path.")
except Exception as e:
    print(f"❌ An error occurred: {e}")

# -----------------------------
# Task 2: Basic Data Analysis
# -----------------------------
print("Statistical Summary:")
print(df.describe(), "\n")

# Grouping example: Mean values per species
grouped = df.groupby("target").mean()
print("Mean values grouped by species (target):")
print(grouped, "\n")

# -----------------------------
# Task 3: Data Visualization
# -----------------------------

# 1. Line chart - mean sepal length across species
df.groupby("target")["sepal length (cm)"].mean().plot(kind="line", marker="o")
plt.title("Mean Sepal Length per Species")
plt.xlabel("Species (0=Setosa, 1=Versicolor, 2=Virginica)")
plt.ylabel("Sepal Length (cm)")
plt.grid(True)
plt.show()

# 2. Bar chart - average petal length per species
df.groupby("target")["petal length (cm)"].mean().plot(kind="bar", color="skyblue")
plt.title("Average Petal Length per Species")
plt.xlabel("Species (0=Setosa, 1=Versicolor, 2=Virginica)")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram - distribution of sepal width
df["sepal width (cm)"].plot(kind="hist", bins=20, color="orange", edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot - sepal length vs petal length
plt.scatter(df["sepal length (cm)"], df["petal length (cm)"], alpha=0.7)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.show()

print("👋 Analysis and visualization complete!")
