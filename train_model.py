import pandas as pd
from src.preprocessing import feature_columns, target_columns
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from src.model import save_mod
import numpy as np

def main():
    #Loading clean data
    path = "data/clean_israel_housing.csv"
    df = pd.read_csv(path)

    #Split the data
    X = df[feature_columns]
    y = df[target_columns]

    #Define which columns are categorical vs numeric
    cat_cols = ["city", "neighborhood", "property_type"]
    num_cols = ["rooms", "area_sqm", "floor", "year_built", "has_elevator", "has_parking"]

    #Define and init a preprocessor to transform columns data
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
        ],
        remainder="drop",
    )
    
    #Split the data to train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

    #here the X_train learn some data (like mean,std for numerical data) and both the X_train and X_test transformed
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    print("Transformed shapes:", X_train_t.shape, X_test_t.shape)
    baseline_value = float(y_train.mean())
    baseline_pred_test = np.full_like(y_test, baseline_value, dtype=float)

    baseline_mae = mean_absolute_error(y_test, baseline_pred_test)
    baseline_rmse = root_mean_squared_error(y_test, baseline_pred_test)

    print("\n=== Baseline (predict mean price) ===")
    print(f"Baseline Test MAE:  {baseline_mae:,.0f} ILS")
    print(f"Baseline Test RMSE: {baseline_rmse:,.0f} ILS")
    #define our model proprties 
    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=25,
        min_samples_leaf=6,
        random_state=42,
        n_jobs=-1
    )

    #Train the model
    model.fit(X_train_t,y_train)

    #after the training we check the results
    predicted_train = model.predict(X_train_t)
    predicted_test = model.predict(X_test_t)

    #parameters that check and hold how much does our model far from the correct price
    mae_train = mean_absolute_error(y_train, predicted_train)
    rmse_train = root_mean_squared_error(y_train, predicted_train)
    mae_test = mean_absolute_error(y_test, predicted_test)
    rmse_test = root_mean_squared_error(y_test, predicted_test)

    print(f"Train MAE:  {mae_train:,.0f} ILS")
    print(f"Train RMSE: {rmse_train:,.0f} ILS")
    print(f"Test  MAE:  {mae_test:,.0f} ILS")
    print(f"Test  RMSE: {rmse_test:,.0f} ILS")

    #save the model after training so we can predict new data without retraining
    save_mod(model,preprocessor)

if __name__=="__main__":
    main()