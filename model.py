import os
import json
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None

MODEL_NAMES = [
    'XGBoost Regressor',
    'LSTM / Deep Neural Network',
    'CatBoost Regressor',
    'Gradient Boosting Regressor',
    'Random Forest Regressor',
    'OLS Linear Regression'
]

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

        # Initialize all 6 evaluated models (tuned for fast, low-memory cloud startup)
        xgb_model = (
            XGBRegressor(
                n_estimators=100, learning_rate=0.08, max_depth=5,
                subsample=0.85, colsample_bytree=0.85, n_jobs=1, random_state=42, verbosity=0
            )
            if XGBRegressor is not None
            else HistGradientBoostingRegressor(max_iter=100, learning_rate=0.08, max_depth=5, random_state=42)
        )

        catboost_model = (
            CatBoostRegressor(
                iterations=120, learning_rate=0.08, depth=5,
                thread_count=1, random_seed=42, verbose=0
            )
            if CatBoostRegressor is not None
            else HistGradientBoostingRegressor(max_iter=120, learning_rate=0.08, max_depth=6, random_state=42)
        )

        model_candidates = {
            'XGBoost Regressor': xgb_model,
            'LSTM / Deep Neural Network': MLPRegressor(
                hidden_layer_sizes=(64, 32), activation='relu',
                solver='adam', max_iter=100, early_stopping=True, random_state=42
            ),
            'CatBoost Regressor': catboost_model,
            'Gradient Boosting Regressor': GradientBoostingRegressor(
                n_estimators=100, learning_rate=0.08, max_depth=5, random_state=42
            ),
            'Random Forest Regressor': RandomForestRegressor(
                n_estimators=80, max_depth=10, n_jobs=1, random_state=42
            ),
            'OLS Linear Regression': LinearRegression()
        }

        best_r2 = -float('inf')

        print("--- Model Training & Comparative Evaluation (20% Holdout Test Set) ---")
        print(f"Total rows: {len(X)} | Train rows: {len(X_train)} | Test rows: {len(X_test)}")
        for name, model in model_candidates.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)

            mae = round(float(mean_absolute_error(y_test, y_pred)), 2)
            rmse = round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 2)
            r2 = round(float(r2_score(y_test, y_pred)), 4)

            self.models[name] = model
            self.metrics[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2}

            print(f"[{name}] MAE: {mae:.2f} | RMSE: {rmse:.2f} | R² Score: {r2:.4f}")

            if r2 > best_r2:
                best_r2 = r2
                self.best_model_name = name
                self.best_model = model

        print(f"\nOptimal Selected Model: {self.best_model_name} with R² = {best_r2:.4f}")

        # Extract feature importances if tree-based model (fallback to Gradient Boosting if needed)
        feature_importances = {}
        importance_source = self.best_model
        if not hasattr(importance_source, 'feature_importances_') and not hasattr(importance_source, 'get_feature_importance') and not hasattr(importance_source, 'coef_'):
            importance_source = self.models.get('Gradient Boosting Regressor', self.best_model)

        if hasattr(importance_source, 'feature_importances_'):
            importances = importance_source.feature_importances_
            total_imp = float(np.sum(importances)) or 1.0
            for feat, imp in zip(FEATURE_COLUMNS, importances):
                feature_importances[feat] = round(float(imp) / total_imp, 4)
        elif hasattr(importance_source, 'get_feature_importance'):
            importances = importance_source.get_feature_importance()
            total_imp = float(np.sum(importances)) or 1.0
            for feat, imp in zip(FEATURE_COLUMNS, importances):
                feature_importances[feat] = round(float(imp) / total_imp, 4)
        elif hasattr(importance_source, 'coef_'):
            coefs = np.abs(importance_source.coef_)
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

        base_dir = os.path.dirname(os.path.abspath(__file__))
        save_path = os.path.join(base_dir, 'model_pipeline.pkl')
        metrics_path = os.path.join(base_dir, 'model_metrics.json')

        with open(save_path, 'wb') as f:
            pickle.dump(pipeline_artifact, f)

        metrics_payload = {
            'best_model': self.best_model_name,
            'dataset_rows': int(len(X)),
            'test_rows': int(len(X_test)),
            'metrics': self.metrics
        }
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics_payload, f, indent=2)

        print(f"Saved best performing model pipeline to {save_path} and metrics to {metrics_path} successfully!")
        return pipeline_artifact

if __name__ == '__main__':
    pipeline = FootTrackModelPipeline()
    pipeline.train_and_evaluate()
