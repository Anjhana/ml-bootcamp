import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

def load_and_prepare_data():
    """Loads the dataset and splits it into training and testing sets."""
    print("--> Loading California Housing dataset...")
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame

    df['MedHouseValue'] = housing.target
    
    # Using a subset of highly correlated features for clear learning:
    # MedInc (Median Income), HouseAge, AveRooms
    X = df[['MedInc', 'HouseAge', 'AveRooms']]
    y = df['MedHouseValue']
    
    return train_test_split(X, y, test_size=0.2, random_state=42)

def scale_features(X_train, X_test):
    """Applies standardization (Z-score normalization) to features."""
    print("--> Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled

def train_model(X_train, y_train):
    """Initializes and trains the Linear Regression model."""
    print("--> Training Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test, feature_names):
    """Evaluates the model and prints production metrics."""
    predictions = model.predict(X_test)
    
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)
    
    print("\n================ MODEL METRICS ================")
    print(f"Root Mean Squared Error (RMSE): ${rmse * 100000:.2f}")
    print(f"R-squared Score (Variance Explained): {r2:.4f}")
    print("===============================================")
    
    print("\nModel Coefficients (Weights):")
    for name, coef in zip(feature_names, model.coef_):
        print(f"  {name}: {coef:.4f}")
    print(f"  Intercept (Bias): {model.intercept_:.4f}\n")
    
    return predictions

def plot_results(y_test, predictions):
    """Generates and saves a visual evaluation plot for the portfolio."""
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, predictions, alpha=0.3, color='blue')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Values ($100k)')
    plt.ylabel('Predicted Values ($100k)')
    plt.title('Linear Regression: Actual vs Predicted Housing Values')
    plt.grid(True)
    plt.savefig('prediction_plot.png')
    print("--> Plot saved as 'prediction_plot.png'")

if __name__ == "__main__":
    # 1. Pipeline Execution
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    feature_names = X_train.columns.tolist()
    
    # 2. Preprocessing
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test)
    
    # 3. Training
    model = train_model(X_train_scaled, y_train)
    
    # 4. Evaluation
    preds = evaluate_model(model, X_test_scaled, y_test, feature_names)
    
    # 5. Visual Output
    plot_results(y_test, preds)