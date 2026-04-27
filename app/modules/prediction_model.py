import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


class PredictionModel:
    def __init__(self, config):
        self.config = config
        self.model_path = config.get('MODEL_PATH', './models')
        self.model = None
        self.scaler = StandardScaler()
        self.target = None
        self.city = None
        self.feature_columns = None
        
        if not os.path.exists(self.model_path):
            os.makedirs(self.model_path)
    
    def _create_time_features(self, df):
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        df['day_of_year'] = df['date'].dt.dayofyear
        df['day_of_week'] = df['date'].dt.dayofweek
        df['month'] = df['date'].dt.month
        df['quarter'] = df['date'].dt.quarter
        
        return df
    
    def _create_lag_features(self, df, target_column, lag_days=7):
        df = df.copy()
        for i in range(1, lag_days + 1):
            df[f'{target_column}_lag_{i}'] = df[target_column].shift(i)
        
        for i in range(1, lag_days + 1):
            df[f'{target_column}_rolling_mean_{i}'] = df[target_column].shift(1).rolling(window=i).mean()
        
        return df
    
    def _prepare_features(self, df, target_column):
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        
        df = self._create_time_features(df)
        df = self._create_lag_features(df, target_column)
        
        feature_columns = [
            'day_of_year', 'day_of_week', 'month', 'quarter',
            f'{target_column}_lag_1', f'{target_column}_lag_2', f'{target_column}_lag_3',
            f'{target_column}_lag_4', f'{target_column}_lag_5', f'{target_column}_lag_6',
            f'{target_column}_lag_7',
            f'{target_column}_rolling_mean_3', f'{target_column}_rolling_mean_7'
        ]
        
        if 'humidity' in df.columns:
            feature_columns.append('humidity')
        if 'pressure' in df.columns:
            feature_columns.append('pressure')
        if 'wind_speed' in df.columns:
            feature_columns.append('wind_speed')
        
        df = df.dropna()
        
        self.feature_columns = [col for col in feature_columns if col in df.columns]
        
        X = df[self.feature_columns].reset_index(drop=True)
        y = df[target_column].reset_index(drop=True)
        
        return X, y, df
    
    def train(self, df, target='temperature', model_type='random_forest'):
        if df.empty:
            raise ValueError("No data provided for training")
        
        self.target = target
        
        X, y, processed_df = self._prepare_features(df, target)
        
        if X.empty or y.empty:
            raise ValueError("No valid features after preprocessing")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        if model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42
            )
        elif model_type == 'linear_regression':
            self.model = LinearRegression()
        elif model_type == 'ridge':
            self.model = Ridge(alpha=1.0)
        elif model_type == 'lasso':
            self.model = Lasso(alpha=1.0)
        elif model_type == 'svr':
            self.model = SVR(kernel='rbf', C=1.0, epsilon=0.1)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.model.fit(X_train_scaled, y_train)
        
        y_pred = self.model.predict(X_test_scaled)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Model training completed. MSE: {mse:.4f}, R2: {r2:.4f}")
        
        return {'mse': mse, 'r2': r2}
    
    def predict(self, days=7):
        if self.model is None:
            raise ValueError("No model loaded. Please train or load a model first.")
        
        if self.feature_columns is None:
            raise ValueError("Feature columns not defined. Please train a model first.")
        
        predictions = []
        dates = []
        last_date = datetime.now()
        
        for i in range(days):
            pred_date = last_date + timedelta(days=i + 1)
            dates.append(pred_date.strftime('%Y-%m-%d'))
            
            features = self._create_prediction_features(pred_date)
            
            if features is not None:
                features_scaled = self.scaler.transform([features])
                prediction = self.model.predict(features_scaled)[0]
                predictions.append(round(float(prediction), 2))
            else:
                predictions.append(None)
        
        return [
            {'date': date, 'prediction': pred}
            for date, pred in zip(dates, predictions)
        ]
    
    def _create_prediction_features(self, prediction_date):
        if self.feature_columns is None:
            return None
        
        features = {}
        
        features['day_of_year'] = prediction_date.timetuple().tm_yday
        features['day_of_week'] = prediction_date.weekday()
        features['month'] = prediction_date.month
        features['quarter'] = (prediction_date.month - 1) // 3 + 1
        
        for col in self.feature_columns:
            if col not in features:
                if 'lag' in col or 'rolling' in col:
                    features[col] = 0
                elif col in ['humidity', 'pressure', 'wind_speed']:
                    features[col] = 50
        
        feature_values = []
        for col in self.feature_columns:
            if col in features:
                feature_values.append(features[col])
            else:
                feature_values.append(0)
        
        return feature_values
    
    def save_model(self, city, target):
        if self.model is None:
            raise ValueError("No model to save")
        
        self.city = city
        model_filename = f"{city}_{target}_model.pkl"
        scaler_filename = f"{city}_{target}_scaler.pkl"
        features_filename = f"{city}_{target}_features.pkl"
        
        model_filepath = os.path.join(self.model_path, model_filename)
        scaler_filepath = os.path.join(self.model_path, scaler_filename)
        features_filepath = os.path.join(self.model_path, features_filename)
        
        joblib.dump(self.model, model_filepath)
        joblib.dump(self.scaler, scaler_filepath)
        joblib.dump(self.feature_columns, features_filepath)
        
        return model_filepath
    
    def load_model(self, city, target):
        model_filename = f"{city}_{target}_model.pkl"
        scaler_filename = f"{city}_{target}_scaler.pkl"
        features_filename = f"{city}_{target}_features.pkl"
        
        model_filepath = os.path.join(self.model_path, model_filename)
        scaler_filepath = os.path.join(self.model_path, scaler_filename)
        features_filepath = os.path.join(self.model_path, features_filename)
        
        if not os.path.exists(model_filepath):
            raise ValueError(f"Model file not found: {model_filepath}")
        
        self.city = city
        self.target = target
        self.model = joblib.load(model_filepath)
        
        if os.path.exists(scaler_filepath):
            self.scaler = joblib.load(scaler_filepath)
        
        if os.path.exists(features_filepath):
            self.feature_columns = joblib.load(features_filepath)
        
        return True
    
    def list_available_models(self):
        if not os.path.exists(self.model_path):
            return []
        
        models = []
        for filename in os.listdir(self.model_path):
            if filename.endswith('_model.pkl'):
                parts = filename.replace('_model.pkl', '').split('_')
                if len(parts) >= 2:
                    city = parts[0]
                    target = '_'.join(parts[1:])
                    models.append({
                        'city': city,
                        'target': target,
                        'filename': filename
                    })
        
        return models
