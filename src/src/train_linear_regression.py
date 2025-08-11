import argparse
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def load_data(path=None, target_col=None):
    if path and os.path.exists(path):
        df = pd.read_csv(path)
        print("Loaded CSV:", path)
        if target_col is None:
            for cand in ["target", "price", "SalePrice", "y"]:
                if cand in df.columns:
                    target_col = cand
                    break
            if target_col is None:
                raise ValueError("Target column not specified and not auto-detected.")
        X = df.drop(columns=[target_col])
        y = df[target_col].values
        return X, y, df
    data = load_diabetes()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    print("No CSV provided — using sklearn diabetes dataset (default).")
    return X, y, pd.concat([X, pd.Series(y, name="target")], axis=1)

def preprocess(X):
    X = X.copy()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    if num_cols:
        imputer = SimpleImputer(strategy="mean")
        X[num_cols] = imputer.fit_transform(X[num_cols])
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    return X

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="Path to CSV dataset (optional)")
    parser.add_argument("--target", default=None, help="Target column name (for CSV)")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    X, y, df = load_data(args.data, args.target)
    X = preprocess(X)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("Coefficients:", model.coef_)
    print("Intercept:", model.intercept_)
    print(f"MAE: {mae:.4f}, MSE: {mse:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}")

    os.makedirs("outputs", exist_ok=True)
    joblib.dump(model, "outputs/linear_model.joblib")

    plt.figure(figsize=(6,6))
    plt.scatter(y_test, y_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "--", linewidth=2)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Actual vs Predicted (Linear Regression)")
    plt.tight_layout()
    plt.savefig("outputs/linear_actual_vs_pred.png", dpi=150)
    print("Saved outputs/linear_actual_vs_pred.png and model to outputs/")

if __name__ == "__main__":
    main()
