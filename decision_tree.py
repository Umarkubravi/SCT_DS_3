# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn import tree

# Load dataset
df = pd.read_csv("bank-full.csv", sep=';')

# Convert categorical data to numeric (BEST METHOD)
df = pd.get_dummies(df, drop_first=True)

# Features and target
X = df.drop('y_yes', axis=1)   # target column becomes y_yes after encoding
y = df['y_yes']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = DecisionTreeClassifier(random_state=42)

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Plot decision tree (limited depth for clarity)
plt.figure(figsize=(15, 8))
tree.plot_tree(model, filled=True, max_depth=3)
plt.title("Decision Tree (Top Levels)")
plt.show()