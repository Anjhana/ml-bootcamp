import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score

def load_and_scale_data():
    print("--> Loading data for Support Vector Regression...")
    housing = fetch_california_housing(as_frame=True)
    X, y = housing.data, housing.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test

def train_svr(X_train, y_train):
    print("--> Training SVR with RBF Kernel (This will take a few seconds)...")
    model = SVR(kernel='rbf', C=1.0, epsilon=0.1)
    model.fit(X_train, y_train)
    return model

def evaluate_and_plot_svr(model, X_test, y_test):
    predictions = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    
    print("\n================ DAY 3.6 SVR METRICS ================")
    print(f"R-squared Score: {r2:.4f}")
    print(f"RMSE: ${rmse * 100000:.2f}")
    print("=====================================================")
    
    # Generate SVR Performance Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, predictions, alpha=0.3, color='orangered') # Orange-Red for SVR!
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
    plt.xlabel('Actual Values ($100k)')
    plt.ylabel('Predicted Values ($100k)')
    plt.title('Day 3.6 Support Vector Regression: Actual vs Predicted')
    plt.grid(True, linestyle='--', alpha=0.6)
    
    plt.savefig('regression/svr/svr_prediction_plot.png')
    print("--> SVR Prediction Plot saved successfully!")

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_scale_data()
    model = train_svr(X_train, y_train)
    evaluate_and_plot_svr(model, X_test, y_test)