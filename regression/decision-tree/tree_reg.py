import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

def load_and_prepare_data():
    print("--> Loading California Housing dataset...")
    housing = fetch_california_housing(as_frame=True)

    # 1. Grab the raw feature data from scikit-learn safely
    X = housing.data 
    
    # 2. Grab the target data cleanly
    y = housing.target
    
    return train_test_split(X, y, test_size=0.2, random_state=42)

def train_tree_model(X_train, y_train):
    print("--> Training Decision Tree Regressor...")
    # max_depth=8 prevents the tree from growing infinitely and overfitting
    model = DecisionTreeRegressor(max_depth=8, random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    
    print("\n================ DAY 2 MODEL METRICS ================")
    print(f"Root Mean Squared Error (RMSE): ${rmse * 100000:.2f}")
    print(f"R-squared Score (Variance Explained): {r2:.4f}")
    print("=====================================================")
    return predictions

def plot_tree_results(y_test, predictions):
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, predictions, alpha=0.3, color='green')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Values ($100k)')
    plt.ylabel('Predicted Values ($100k)')
    plt.title('Day 2 Decision Tree: Actual vs Predicted')
    plt.grid(True)
    plt.savefig('regression/decision-tree/tree_prediction_plot.png')
    print("--> Day 2 Plot saved successfully!")

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    # Note: Decision Trees don't require feature scaling to work properly!
    model = train_tree_model(X_train, y_train)
    preds = evaluate_model(model, X_test, y_test)
    plot_tree_results(y_test, preds)