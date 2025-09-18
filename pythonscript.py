#  Task 1: Load and Explore Dataset
# Save as iris_analysis.py and run with: python iris_analysis.py
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load dataset
try:
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    print(f"Dataset loaded: shape={df.shape}")
except Exception as e:
    print("Error loading dataset:", e)
    raise

# Print first rows (no IPython display)
print("\nFirst 5 rows:")
print(df.head().to_string())

# Structure & missing values
print("\nInfo:")
df.info()
print("\nMissing values per column:")
print(df.isnull().sum())

# Clean & add species column
df_clean = df.dropna()
df_clean['species'] = df_clean['target'].map(dict(enumerate(iris.target_names)))

# Summary statistics
print("\nSummary statistics:")
print(df_clean.describe().to_string())

# Grouping
print("\nMean values grouped by species:")
print(df_clean.groupby('species').mean().to_string())

# Save plots to png files (and show if environment supports GUI)
plt.figure(figsize=(10,5))
plt.plot(df_clean.index, df_clean['sepal length (cm)'], label='Sepal length (cm)')
plt.title('Line Chart: Sepal Length Across Samples')
plt.xlabel('Sample index')
plt.ylabel('Sepal length (cm)')
plt.legend()
plt.tight_layout()
plt.savefig('line_sepal_length.png')
plt.close()

plt.figure(figsize=(8,5))
sns.barplot(x='species', y='petal length (cm)', data=df_clean, ci=None)
plt.title('Bar Chart: Average Petal Length by Species')
plt.xlabel('Species')
plt.ylabel('Average petal length (cm)')
plt.tight_layout()
plt.savefig('bar_avg_petal_length_by_species.png')
plt.close()

plt.figure(figsize=(8,5))
plt.hist(df_clean['sepal width (cm)'], bins=20, edgecolor='black')
plt.title('Histogram: Distribution of Sepal Width')
plt.xlabel('Sepal width (cm)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig('hist_sepal_width.png')
plt.close()

plt.figure(figsize=(8,5))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df_clean)
plt.title('Scatter Plot: Sepal Length vs Petal Length')
plt.xlabel('Sepal length (cm)')
plt.ylabel('Petal length (cm)')
plt.tight_layout()
plt.savefig('scatter_sepal_vs_petal.png')
plt.close()

print("\nPlots saved as PNG files in the current directory.")
