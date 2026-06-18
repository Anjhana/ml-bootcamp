import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

def load_and_prepare_data():
    """Loads the clean California Housing dataset with pure physical features."""
    print("--> Loading California Housing dataset safely...")
    housing = fetch_california_housing(as_frame=True)
    X = housing.data
    y = housing.target
    return train_test_split(X, y, test_size=0.2, random_state=42)

def train_forest_model(X_train, y_train):
    """Initializes and trains the ensemble Random Forest model."""
    print("--> Training Random Forest Regressor (Building 100 parallel trees)...")
    
    # n_estimators=100: Builds an army of 100 independent decision trees.
    # max_depth=10: Restricts each tree from growing too deep to prevent overfitting.
    # n_jobs=-1: CRITICAL FOR SENIOR DEV—Tells scikit-learn to utilize ALL available CPU 
    #            cores on your machine to train the trees in parallel.
    model = RandomForestRegressor(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluates the ensemble model and prints comparative production metrics."""
    predictions = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    
    print("\n================ DAY 3 MODEL METRICS ================")
    print(f"Root Mean Squared Error (RMSE): ${rmse * 100000:.2f}")
    print(f"R-squared Score (Variance Explained): {r2:.4f}")
    print("=====================================================")
    return predictions

def plot_forest_results(y_test, predictions):
    """Generates and saves a high-contrast performance scatter plot."""
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, predictions, alpha=0.3, color='purple') # Purple for Day 3!
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Values ($100k)')
    plt.ylabel('Predicted Values ($100k)')
    plt.title('Day 3 Random Forest: Actual vs Predicted')
    plt.grid(True)
    plt.savefig('regression/random-forest/random_forest_prediction_plot.png')
    print("--> Day 3 Plot saved to regression/random-forest/random_forest_prediction_plot.png")

if __name__ == "__main__":
    # Execute the ML Pipeline Assembly Line
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    model = train_forest_model(X_train, y_train)
    preds = evaluate_model(model, X_test, y_test)
    plot_forest_results(y_test, preds)