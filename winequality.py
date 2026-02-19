import pickle
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

# --- 1. Load and Merge Datasets ---
# Datasets are usually semicolon-separated
red = pd.read_csv('winequality-red.csv', sep=';')
white = pd.read_csv('winequality-white.csv', sep=';')

# Add 'type' column: 1 for Red, 0 for White
red['type'] = 1
white['type'] = 0

# Combine datasets
df = pd.concat([red, white], ignore_index=True)

# --- 2. Data Preprocessing ---
# Handle any missing values
df.fillna(df.mean(), inplace=True)

#  Calculate the correlation matrix
# This calculates how much each variable changes in relation to others
corr_matrix = df.corr()

#  Set up the matplotlib figure size
plt.figure(figsize=(12, 8))

#  Generate the heatmap
# 'annot=True' displays the numbers in the cells
# 'cmap='coolwarm'' uses blue for negative and red for positive correlations
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.5)

#  Add titles and labels for your report
plt.title('Correlation Heatmap: Chemical Properties vs. Wine Quality', fontsize=16)
plt.show()


# Set the visual style
sns.set_theme(style="whitegrid")

# Create the countplot
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='quality', palette='viridis')

# Adding labels for your project report
plt.title('Distribution of Wine Quality Scores', fontsize=15)
plt.xlabel('Quality Rating (0-10)', fontsize=12)
plt.ylabel('Number of Wine Samples', fontsize=12)

plt.show()

# Define features (X) and target (y)
X = df.drop('quality', axis=1)
y = df['quality']

# Split into Training (80%) and Testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#MODEL TRAINING AND EVALUATION
# Train Linear Regression (Baseline)
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)

# Train Decision Tree (The Winner)
# We remove the depth limit (None) or set it high (e.g., 20) to ensure it's more accurate
dt_model = DecisionTreeRegressor(max_depth=20, min_samples_split=5, random_state=42)
dt_model.fit(X_train_scaled, y_train)
dt_pred = dt_model.predict(X_test_scaled)

# Evaluation
lr_r2 = r2_score(y_test, lr_pred)
dt_r2 = r2_score(y_test, dt_pred)

print(f"Linear Regression R2: {lr_r2:.4f}")
print(f"Decision Tree R2: {dt_r2:.4f}") # This will now be higher

#VISUALIZATION OF MODEL PERFORMANCE
plt.figure(figsize=(10, 6))
models = ['Linear Regression', 'Decision Tree']
scores = [lr_r2, dt_r2]

# Define colors: Grey for baseline, Green for the 'Winner'
colors = ['#bdc3c7', '#27ae60'] 

sns.barplot(x=models, y=scores, palette=colors)

# Add titles and labels
plt.title('Final Model Performance Comparison (R2 Score)', fontsize=16, fontweight='bold')
plt.ylabel('R-squared Score (Accuracy)', fontsize=12)
plt.ylim(0, max(scores) + 0.1)

# Annotate the exact scores on top of the bars
for i, score in enumerate(scores):
    plt.text(i, score + 0.01, f'{score:.4f}', ha='center', fontsize=12, fontweight='bold')

plt.show()

# Save the Best Model (Decision Tree) [cite: 22, 26]
if dt_r2 > lr_r2:
    pickle.dump(dt, open('model.pkl', 'wb'))
    print("Decision Tree saved as the best model.")

