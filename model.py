import os
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURE_COLUMNS = [
    'latitude',
    'longitude',
    'temperature_2m',
    'relative_humidity_2m',
    'precipitation',
    'wind_speed_10m',
    'is_weekend',
    'hour_of_day',
    'month',
    'telecom_call_density',
    'telecom_sms_density',
    'telecom_internet_density',
    'wifi_probe_count'
]

TARGET_COLUMN = 'footfall_count'

class FootTrackModelPipeline:
    def __init__(self, dataset_path='footfall_real_dataset.csv'):
        self.dataset_path = dataset_path
        self.scaler = StandardScaler()
        self.models = {}
        self.metrics = {}
        self.best_model_name = None
        self.best_model = None

    def load_data(self):
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Dataset path {self.dataset_path} does not exist. Run data_ingestion.py first.")
        df = pd.read_csv(self.dataset_path)
        X = df[FEATURE_COLUMNS]
        y = df[TARGET_COLUMN]
        return X, y, df

    def train_and_evaluate(self):
        X, y, df = self.load_data()

        # Train-test split (80/20 ratio)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

        # Fit StandardScaler on feature set
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Initialize the 3 models
        model_candidates = {
            'Gradient Boosting Regressor': GradientBoostingRegressor(
                n_estimators=180, learning_rate=0.08, max_depth=6, random_state=42
            ),
            'Random Forest Regressor': RandomForestRegressor(
                n_estimators=150, max_depth=12, random_state=42
            ),
            'OLS Linear Regression': LinearRegression()
        }

        best_r2 = -float('inf')

        print("--- Model Training & Comparative Evaluation ---")
        for name, model in model_candidates.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)

            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)

            self.models[name] = model
            self.metrics[name] = {
                'MAE': round(float(mae), 3),
                'RMSE': round(float(rmse), 3),
                'R2': round(float(r2), 4)
            }

            print(f"[{name}] MAE: {mae:.2f} | RMSE: {rmse:.2f} | R² Score: {r2:.4f}")

            if r2 > best_r2:
                best_r2 = r2
                self.best_model_name = name
                self.best_model = model

        print(f"\nOptimal Selected Model: {self.best_model_name} with R² = {best_r2:.4f}")

        # Extract feature importances if tree-based model
        feature_importances = {}
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
            for feat, imp in zip(FEATURE_COLUMNS, importances):
                feature_importances[feat] = round(float(imp), 4)
        elif hasattr(self.best_model, 'coef_'):
            coefs = np.abs(self.best_model.coef_)
            coefs_norm = coefs / np.sum(coefs)
            for feat, imp in zip(FEATURE_COLUMNS, coefs_norm):
                feature_importances[feat] = round(float(imp), 4)

        pipeline_artifact = {
            'best_model_name': self.best_model_name,
            'best_model': self.best_model,
            'scaler': self.scaler,
            'feature_names': FEATURE_COLUMNS,
            'metrics': self.metrics,
            'feature_importances': feature_importances,
            'all_models': self.models
        }

        save_path = 'model_pipeline.pkl'
        if os.path.exists('D:\\FootTrack_AI'):
            save_path = os.path.join('D:\\FootTrack_AI', 'model_pipeline.pkl')

        with open(save_path, 'wb') as f:
            pickle.dump(pipeline_artifact, f)

        print(f"Saved best performing model pipeline to {save_path} successfully!")
        return pipeline_artifact

if __name__ == '__main__':
    pipeline = FootTrackModelPipeline()
    pipeline.train_and_evaluate()
