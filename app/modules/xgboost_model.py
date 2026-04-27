import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score


class XGBoostModel:
    def __init__(self, config):
        self.config = config
        self.model_path = config.get('MODEL_PATH', './models')
        self.model = None
        self.scaler = StandardScaler()
        self.target = None
        self.city = None
        self.feature_columns = None
        self.last_features = None
        
        if not os.path.exists(self.model_path):
            os.makedirs(self.model_path)
    
    def _create_time_features(self, df):
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        df['day_of_year'] = df['date'].dt.dayofyear
        df['day_of_week'] = df['date'].dt.dayofweek
        df['month'] = df['date'].dt.month
        df['quarter'] = df['date'].dt.quarter
        df['week_of_year'] = df['date'].dt.isocalendar().week.astype(int)
        
        return df
    
    def _create_lag_features(self, df, target_column, lag_days=14):
        df = df.copy()
        for i in range(1, lag_days + 1):
            df[f'{target_column}_lag_{i}'] = df[target_column].shift(i)
        
        for window in [3, 7, 14]:
            df[f'{target_column}_rolling_mean_{window}'] = df[target_column].shift(1).rolling(window=window).mean()
            df[f'{target_column}_rolling_std_{window}'] = df[target_column].shift(1).rolling(window=window).std()
            df[f'{target_column}_rolling_min_{window}'] = df[target_column].shift(1).rolling(window=window).min()
            df[f'{target_column}_rolling_max_{window}'] = df[target_column].shift(1).rolling(window=window).max()
        
        return df
    
    def _prepare_features(self, df, target_column):
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        
        df = self._create_time_features(df)
        df = self._create_lag_features(df, target_column)
        
        feature_columns = [
            'day_of_year', 'day_of_week', 'month', 'quarter', 'week_of_year'
        ]
        
        for i in range(1, 15):
            col = f'{target_column}_lag_{i}'
            if col in df.columns:
                feature_columns.append(col)
        
        for window in [3, 7, 14]:
            for stat in ['mean', 'std', 'min', 'max']:
                col = f'{target_column}_rolling_{stat}_{window}'
                if col in df.columns:
                    feature_columns.append(col)
        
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
    
    def _train_with_time_series_cv(self, X, y, n_splits=5):
        tscv = TimeSeriesSplit(n_splits=n_splits, gap=0)
        
        cv_scores = {'mse': [], 'r2': []}
        best_model = None
        best_mse = float('inf')
        best_scaler = None
        
        fold_idx = 0
        for train_idx, test_idx in tscv.split(X):
            print(f"\n--- XGBoost TimeSeries CV Fold {fold_idx + 1}/{n_splits} ---")
            print(f"Train indices: {train_idx[0]} to {train_idx[-1]} (size: {len(train_idx)})")
            print(f"Test indices: {test_idx[0]} to {test_idx[-1]} (size: {len(test_idx)})")
            
            X_train_fold = X.iloc[train_idx] if hasattr(X, 'iloc') else X[train_idx]
            X_test_fold = X.iloc[test_idx] if hasattr(X, 'iloc') else X[test_idx]
            y_train_fold = y.iloc[train_idx] if hasattr(y, 'iloc') else y[train_idx]
            y_test_fold = y.iloc[test_idx] if hasattr(y, 'iloc') else y[test_idx]
            
            fold_scaler = StandardScaler()
            X_train_scaled = fold_scaler.fit_transform(X_train_fold)
            X_test_scaled = fold_scaler.transform(X_test_fold)
            
            model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=3,
                gamma=0.1,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1
            )
            
            model.fit(
                X_train_scaled, y_train_fold,
                eval_set=[(X_test_scaled, y_test_fold)],
                early_stopping_rounds=30,
                verbose=False
            )
            
            y_pred = model.predict(X_test_scaled)
            mse = mean_squared_error(y_test_fold, y_pred)
            r2 = r2_score(y_test_fold, y_pred)
            
            cv_scores['mse'].append(mse)
            cv_scores['r2'].append(r2)
            
            print(f"Fold {fold_idx + 1} - MSE: {mse:.4f}, R2: {r2:.4f}")
            
            if mse < best_mse:
                best_mse = mse
                best_model = model
                best_scaler = fold_scaler
            
            fold_idx += 1
        
        if cv_scores['mse']:
            avg_mse = np.mean(cv_scores['mse'])
            avg_r2 = np.mean(cv_scores['r2'])
            print(f"\n--- XGBoost CV Results ---")
            print(f"Average MSE: {avg_mse:.4f}")
            print(f"Average R2: {avg_r2:.4f}")
        else:
            avg_mse = float('nan')
            avg_r2 = float('nan')
        
        return best_model, best_scaler, avg_mse, avg_r2, cv_scores
    
    def train(self, df, target='temperature', use_time_series_cv=True, n_splits=5):
        if df.empty:
            raise ValueError("No data provided for training")
        
        self.target = target
        
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        
        X, y, processed_df = self._prepare_features(df, target)
        
        if X.empty or y.empty:
            raise ValueError("No valid features after preprocessing")
        
        if use_time_series_cv and len(X) >= 50:
            print(f"\n{'='*60}")
            print(f"XGBoost Training with TimeSeriesSplit (n_splits={n_splits})")
            print(f"{'='*60}")
            
            self.model, self.scaler, mse, r2, cv_scores = self._train_with_time_series_cv(
                X, y, n_splits=n_splits
            )
            
            if self.model is None:
                print("TimeSeriesCV failed, falling back to simple time-based split...")
                use_time_series_cv = False
        else:
            use_time_series_cv = False
        
        if not use_time_series_cv or self.model is None:
            print(f"\n{'='*60}")
            print(f"XGBoost Training with Simple Time-Based Split")
            print(f"{'='*60}")
            
            train_size = int(len(X) * 0.8)
            
            print(f"Train samples: {train_size}, Test samples: {len(X) - train_size}")
            print(f"Data is sorted by date, no shuffle applied")
            
            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]
            
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            self.model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=3,
                gamma=0.1,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1
            )
            
            self.model.fit(
                X_train_scaled, y_train,
                eval_set=[(X_test_scaled, y_test)],
                early_stopping_rounds=30,
                verbose=False
            )
            
            y_pred = self.model.predict(X_test_scaled)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
        
        self.last_features = processed_df[self.feature_columns].tail(14)
        
        print(f"\n{'='*60}")
        print(f"XGBoost Model training completed.")
        print(f"Final MSE: {mse:.4f}, R2: {r2:.4f}")
        print(f"{'='*60}")
        
        return {'mse': float(mse), 'r2': float(r2)}
    
    def predict(self, days=7):
        if self.model is None:
            raise ValueError("No model loaded. Please train or load a model first.")
        
        if self.feature_columns is None:
            raise ValueError("Feature columns not defined. Please train a model first.")
        
        predictions = []
        dates = []
        last_date = datetime.now()
        
        if self.last_features is not None:
            last_values = self.last_features.copy()
        else:
            last_values = pd.DataFrame(columns=self.feature_columns)
        
        for i in range(days):
            pred_date = last_date + timedelta(days=i + 1)
            dates.append(pred_date.strftime('%Y-%m-%d'))
            
            features = self._create_prediction_features(pred_date, last_values)
            
            if features is not None:
                features_scaled = self.scaler.transform([features])
                prediction = self.model.predict(features_scaled)[0]
                predictions.append(round(float(prediction), 2))
                
                if len(last_values) > 0:
                    new_row = last_values.iloc[-1].copy()
                    new_row[f'{self.target}_lag_1'] = prediction
                    for j in range(2, 15):
                        lag_col = f'{self.target}_lag_{j}'
                        prev_lag_col = f'{self.target}_lag_{j-1}'
                        if lag_col in new_row.index and prev_lag_col in last_values.columns:
                            new_row[lag_col] = last_values.iloc[-1][prev_lag_col] if len(last_values) > 0 else new_row[lag_col]
                    
                    if len(last_values) >= 3:
                        new_row[f'{self.target}_rolling_mean_3'] = last_values[f'{self.target}_lag_1'].tail(2).mean() if len(last_values) >= 2 else prediction
                    
                    last_values = pd.concat([last_values, pd.DataFrame([new_row])], ignore_index=True)
            else:
                predictions.append(None)
        
        return [
            {'date': date, 'prediction': pred}
            for date, pred in zip(dates, predictions)
        ]
    
    def _create_prediction_features(self, prediction_date, last_values):
        if self.feature_columns is None:
            return None
        
        features = {}
        
        features['day_of_year'] = prediction_date.timetuple().tm_yday
        features['day_of_week'] = prediction_date.weekday()
        features['month'] = prediction_date.month
        features['quarter'] = (prediction_date.month - 1) // 3 + 1
        features['week_of_year'] = prediction_date.isocalendar()[1]
        
        if len(last_values) > 0:
            last_row = last_values.iloc[-1]
            for col in self.feature_columns:
                if col in last_row.index:
                    features[col] = last_row[col]
        
        feature_values = []
        for col in self.feature_columns:
            if col in features:
                feature_values.append(features[col])
            else:
                feature_values.append(0)
        
        return feature_values
    
    def predict_for_stacking(self, X):
        if self.model is None:
            raise ValueError("No model loaded. Please train or load a model first.")
        
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        return predictions.reshape(-1, 1)
    
    def save_model(self, city, target):
        if self.model is None:
            raise ValueError("No model to save")
        
        self.city = city
        model_filename = f"{city}_{target}_xgboost_model.pkl"
        scaler_filename = f"{city}_{target}_xgboost_scaler.pkl"
        features_filename = f"{city}_{target}_xgboost_features.pkl"
        last_values_filename = f"{city}_{target}_xgboost_last_values.pkl"
        
        model_filepath = os.path.join(self.model_path, model_filename)
        scaler_filepath = os.path.join(self.model_path, scaler_filename)
        features_filepath = os.path.join(self.model_path, features_filename)
        last_values_filepath = os.path.join(self.model_path, last_values_filename)
        
        joblib.dump(self.model, model_filepath)
        joblib.dump(self.scaler, scaler_filepath)
        joblib.dump(self.feature_columns, features_filepath)
        if self.last_features is not None:
            joblib.dump(self.last_features, last_values_filepath)
        
        return model_filepath
    
    def load_model(self, city, target):
        model_filename = f"{city}_{target}_xgboost_model.pkl"
        scaler_filename = f"{city}_{target}_xgboost_scaler.pkl"
        features_filename = f"{city}_{target}_xgboost_features.pkl"
        last_values_filename = f"{city}_{target}_xgboost_last_values.pkl"
        
        model_filepath = os.path.join(self.model_path, model_filename)
        scaler_filepath = os.path.join(self.model_path, scaler_filename)
        features_filepath = os.path.join(self.model_path, features_filename)
        last_values_filepath = os.path.join(self.model_path, last_values_filename)
        
        if not os.path.exists(model_filepath):
            raise ValueError(f"Model file not found: {model_filepath}")
        
        self.city = city
        self.target = target
        self.model = joblib.load(model_filepath)
        
        if os.path.exists(scaler_filepath):
            self.scaler = joblib.load(scaler_filepath)
        
        if os.path.exists(features_filepath):
            self.feature_columns = joblib.load(features_filepath)
        
        if os.path.exists(last_values_filepath):
            self.last_features = joblib.load(last_values_filepath)
        
        return True
