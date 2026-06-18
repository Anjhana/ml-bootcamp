import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

def load_and_scale_data():
    print("--> Loading California Housing dataset...")
    housing = fetch_california_housing(as_frame=True)
    X, y = housing.data, housing.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns

def evaluate_and_print_weights(name, model, X_test, y_test, feature_names):
    predictions = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    
    print(f"\n================ {name.upper()} METRICS ================")
    print(f"R-squared Score: {r2:.4f}")
    print(f"RMSE: ${rmse * 100000:.2f}")
    return model.coef_

def plot_weight_comparison(feature_names, ridge_coefs, lasso_coefs):
    """Generates a side-by-side bar chart showing feature weight compression."""
    print("--> Generating Regularization Weight Comparison Plot...")
    x = np.arange(len(feature_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width/2, ridge_coefs, width, label='Ridge (L2 - Shrunk)', color='royalblue', edgecolor='black')
    ax.bar(x + width/2, lasso_coefs, width, label='Lasso (L1 - Feature Selection)', color='orange', edgecolor='black')

    ax.set_ylabel('Weight Value (Coefficient Magnitude)')
    ax.set_title('Regularization Impact: Ridge vs Lasso Feature Weights')
    ax.set_xticks(x)
    ax.set_xticklabels(feature_names, rotation=45, ha='right')
    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig('regression/regularization/weight_comparison_plot.png')
    print("--> Regularization Plot saved successfully!")

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, feature_names = load_and_scale_data()
    
    ridge_model = Ridge(alpha=1.0, random_state=42).fit(X_train, y_train)
    ridge_coefs = evaluate_and_print_weights("Ridge (L2)", ridge_model, X_test, y_test, feature_names)
    
    lasso_model = Lasso(alpha=0.01, random_state=42).fit(X_train, y_train)
    lasso_coefs = evaluate_and_print_weights("Lasso (L1)", lasso_model, X_test, y_test, feature_names)
    
    plot_weight_comparison(feature_names, ridge_coefs, lasso_coefs)