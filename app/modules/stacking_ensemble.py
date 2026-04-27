import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

from app.modules.sarima_model import SARIMAModel
from app.modules.xgboost_model import XGBoostModel

try:
    from app.modules.lstm_model import LSTMModel
    LSTM_AVAILABLE = True
except ImportError:
    LSTM_AVAILABLE = False


class StackingEnsemble:
    def __init__(self, config):
        self.config = config
        self.model_path = config.get('MODEL_PATH', './models')
        self.target = None
        self.city = None
        self.feature_columns = None
        
        self.sarima_model = None
        self.xgboost_model = None
        self.lstm_model = None
        
        self.meta_learner = LinearRegression()
        self.meta_scaler = StandardScaler()
        
        self.model_weights = None
        self.base_models_predictions = None
        self.cv_results = None
        
        self.n_splits = 5
        self.gap = 0
        
        if not os.path.exists(self.model_path):
            os.makedirs(self.model_path)
    
    def _prepare_features(self, df, target_column):
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        
        xgboost = XGBoostModel(self.config)
        X, y, processed_df = xgboost._prepare_features(df, target_column)
        
        self.feature_columns = xgboost.feature_columns
        
        return X, y, processed_df, df
    
    def _time_series_cv(self, X, y, df, n_splits=5):
        tscv = TimeSeriesSplit(n_splits=n_splits, gap=self.gap)
        
        cv_predictions = {
            'sarima': [],
            'xgboost': [],
            'lstm': [],
            'actual': [],
            'fold_indices': []
        }
        
        cv_metrics = {
            'sarima': {'mse': [], 'r2': [], 'mae': []},
            'xgboost': {'mse': [], 'r2': [], 'mae': []},
            'lstm': {'mse': [], 'r2': [], 'mae': []},
            'ensemble': {'mse': [], 'r2': [], 'mae': []}
        }
        
        fold_idx = 0
        for train_idx, test_idx in tscv.split(X):
            print(f"\n=== Time Series CV Fold {fold_idx + 1}/{n_splits} ===")
            print(f"Train: {len(train_idx)} samples, Test: {len(test_idx)} samples")
            
            X_train, X_test = X.iloc[train_idx] if hasattr(X, 'iloc') else X[train_idx], \
                              X.iloc[test_idx] if hasattr(X, 'iloc') else X[test_idx]
            y_train, y_test = y.iloc[train_idx] if hasattr(y, 'iloc') else y[train_idx], \
                              y.iloc[test_idx] if hasattr(y, 'iloc') else y[test_idx]
            
            train_df = df.iloc[train_idx].reset_index(drop=True)
            test_df = df.iloc[test_idx].reset_index(drop=True)
            
            sarima_pred = self._train_and_predict_sarima(train_df, test_df, y_test)
            xgboost_pred = self._train_and_predict_xgboost(X_train, y_train, X_test)
            
            lstm_pred = None
            if LSTM_AVAILABLE:
                try:
                    lstm_pred = self._train_and_predict_lstm(train_df, test_df, y_test)
                except Exception as e:
                    print(f"LSTM failed in fold {fold_idx}: {e}")
                    lstm_pred = np.zeros(len(y_test))
            else:
                lstm_pred = np.zeros(len(y_test))
            
            sarima_pred = self._handle_nan_predictions(sarima_pred, y_test)
            xgboost_pred = self._handle_nan_predictions(xgboost_pred, y_test)
            lstm_pred = self._handle_nan_predictions(lstm_pred, y_test)
            
            cv_predictions['sarima'].extend(sarima_pred.flatten())
            cv_predictions['xgboost'].extend(xgboost_pred.flatten())
            cv_predictions['lstm'].extend(lstm_pred.flatten())
            cv_predictions['actual'].extend(y_test.values if hasattr(y_test, 'values') else y_test)
            cv_predictions['fold_indices'].extend([fold_idx] * len(y_test))
            
            for model_name, pred in [('sarima', sarima_pred), ('xgboost', xgboost_pred), ('lstm', lstm_pred)]:
                if len(pred) > 0 and not np.all(pred == 0):
                    mse = mean_squared_error(y_test, pred)
                    r2 = r2_score(y_test, pred)
                    mae = mean_absolute_error(y_test, pred)
                    cv_metrics[model_name]['mse'].append(mse)
                    cv_metrics[model_name]['r2'].append(r2)
                    cv_metrics[model_name]['mae'].append(mae)
                    
                    print(f"  {model_name.upper()} - MSE: {mse:.4f}, R2: {r2:.4f}, MAE: {mae:.4f}")
            
            fold_idx += 1
        
        self.base_models_predictions = cv_predictions
        self.cv_results = cv_metrics
        
        return cv_predictions, cv_metrics
    
    def _handle_nan_predictions(self, pred, y_true):
        pred = np.array(pred).flatten()
        y_true = np.array(y_true).flatten()
        
        nan_mask = np.isnan(pred) | np.isinf(pred)
        if np.any(nan_mask):
            pred[nan_mask] = np.mean(y_true[~nan_mask]) if np.sum(~nan_mask) > 0 else 0
        
        return pred.reshape(-1, 1)
    
    def _train_and_predict_sarima(self, train_df, test_df, y_test):
        try:
            sarima = SARIMAModel(self.config)
            sarima.train(train_df, target=self.target, auto_select=True)
            
            predictions = []
            train_series = train_df.set_index('date')[self.target].astype(float)
            
            for i in range(len(test_df)):
                try:
                    extended_series = pd.concat([train_series, pd.Series(predictions, index=test_df['date'].iloc[:i])])
                    from statsmodels.tsa.statespace.sarimax import SARIMAX
                    
                    model = SARIMAX(
                        extended_series,
                        order=sarima.order,
                        seasonal_order=sarima.seasonal_order,
                        enforce_stationarity=False,
                        enforce_invertibility=False
                    )
                    results = model.fit(disp=False, maxiter=100)
                    pred = results.get_forecast(steps=1).predicted_mean.iloc[0]
                    predictions.append(pred)
                except:
                    if len(predictions) > 0:
                        predictions.append(predictions[-1])
                    else:
                        predictions.append(train_series.mean())
            
            return np.array(predictions).reshape(-1, 1)
        except Exception as e:
            print(f"SARIMA prediction error: {e}")
            return np.full((len(y_test), 1), np.mean(y_test) if len(y_test) > 0 else 0)
    
    def _train_and_predict_xgboost(self, X_train, y_train, X_test):
        try:
            xgboost = XGBoostModel(self.config)
            
            xgboost.feature_columns = self.feature_columns
            xgboost.target = self.target
            
            xgboost.scaler.fit(X_train)
            X_train_scaled = xgboost.scaler.transform(X_train)
            X_test_scaled = xgboost.scaler.transform(X_test)
            
            import xgboost as xgb
            xgboost.model = xgb.XGBRegressor(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1
            )
            
            xgboost.model.fit(X_train_scaled, y_train, verbose=False)
            
            predictions = xgboost.model.predict(X_test_scaled)
            return predictions.reshape(-1, 1)
        except Exception as e:
            print(f"XGBoost prediction error: {e}")
            return np.zeros((len(X_test), 1))
    
    def _train_and_predict_lstm(self, train_df, test_df, y_test):
        try:
            lstm = LSTMModel(self.config)
            lstm.train(train_df, target=self.target, epochs=50, batch_size=16)
            
            X_full, y_full, _, _ = self._prepare_features(
                pd.concat([train_df, test_df], ignore_index=True), 
                self.target
            )
            
            test_start_idx = len(train_df) - lstm.sequence_length
            if test_start_idx < 0:
                test_start_idx = 0
            
            X_test_seq = X_full[test_start_idx:len(train_df) + len(test_df)]
            
            predictions = lstm.predict_for_stacking(X_test_seq)
            
            if len(predictions) >= len(y_test):
                return predictions[-len(y_test):]
            else:
                padding = np.full((len(y_test) - len(predictions), 1), np.mean(y_test))
                return np.vstack([padding, predictions])
        except Exception as e:
            print(f"LSTM prediction error: {e}")
            return np.zeros((len(y_test), 1))
    
    def _train_meta_learner(self, cv_predictions):
        sarima_pred = np.array(cv_predictions['sarima']).reshape(-1, 1)
        xgboost_pred = np.array(cv_predictions['xgboost']).reshape(-1, 1)
        lstm_pred = np.array(cv_predictions['lstm']).reshape(-1, 1)
        actual = np.array(cv_predictions['actual'])
        
        meta_features = np.hstack([sarima_pred, xgboost_pred, lstm_pred])
        
        valid_mask = ~np.isnan(meta_features).any(axis=1) & ~np.isnan(actual)
        meta_features_clean = meta_features[valid_mask]
        actual_clean = actual[valid_mask]
        
        if len(meta_features_clean) < 10:
            raise ValueError("Not enough valid data for training meta learner")
        
        meta_features_scaled = self.meta_scaler.fit_transform(meta_features_clean)
        
        self.meta_learner.fit(meta_features_scaled, actual_clean)
        
        self.model_weights = {
            'sarima': self.meta_learner.coef_[0] if hasattr(self.meta_learner, 'coef_') else 0.33,
            'xgboost': self.meta_learner.coef_[1] if hasattr(self.meta_learner, 'coef_') else 0.33,
            'lstm': self.meta_learner.coef_[2] if hasattr(self.meta_learner, 'coef_') else 0.34,
            'intercept': self.meta_learner.intercept_ if hasattr(self.meta_learner, 'intercept_') else 0
        }
        
        meta_predictions = self.meta_learner.predict(meta_features_scaled)
        
        mse = mean_squared_error(actual_clean, meta_predictions)
        r2 = r2_score(actual_clean, meta_predictions)
        mae = mean_absolute_error(actual_clean, meta_predictions)
        
        print(f"\n=== Meta Learner (Linear Regression) Results ===")
        print(f"Weights - SARIMA: {self.model_weights['sarima']:.4f}, XGBoost: {self.model_weights['xgboost']:.4f}, LSTM: {self.model_weights['lstm']:.4f}")
        print(f"Intercept: {self.model_weights['intercept']:.4f}")
        print(f"Ensemble - MSE: {mse:.4f}, R2: {r2:.4f}, MAE: {mae:.4f}")
        
        return {'mse': mse, 'r2': r2, 'mae': mae, 'weights': self.model_weights}
    
    def train(self, df, target='temperature', n_splits=5):
        if df.empty:
            raise ValueError("No data provided for training")
        
        self.target = target
        
        X, y, processed_df, original_df = self._prepare_features(df, target)
        
        min_samples = n_splits * 10 + self.gap
        if len(X) < min_samples:
            raise ValueError(f"Not enough data for TimeSeriesCV with {n_splits} splits. Need at least {min_samples} samples.")
        
        print(f"\n{'='*60}")
        print(f"Stacking Ensemble Training with TimeSeriesSplit")
        print(f"{'='*60}")
        print(f"Total samples: {len(X)}")
        print(f"Target: {target}")
        print(f"CV Splits: {n_splits}")
        print(f"Base Models: SARIMA (Trend) + XGBoost (Non-linear) + LSTM (Long-term)")
        print(f"Meta Learner: Linear Regression")
        print(f"{'='*60}")
        
        cv_predictions, cv_metrics = self._time_series_cv(X, y, original_df, n_splits)
        
        meta_results = self._train_meta_learner(cv_predictions)
        
        print("\n=== Training Base Models on Full Dataset ===")
        
        self.sarima_model = SARIMAModel(self.config)
        try:
            self.sarima_model.train(original_df, target=target, auto_select=True)
            print("SARIMA model trained on full dataset")
        except Exception as e:
            print(f"SARIMA training failed: {e}")
        
        self.xgboost_model = XGBoostModel(self.config)
        try:
            self.xgboost_model.train(original_df, target=target)
            print("XGBoost model trained on full dataset")
        except Exception as e:
            print(f"XGBoost training failed: {e}")
        
        if LSTM_AVAILABLE:
            self.lstm_model = LSTMModel(self.config)
            try:
                self.lstm_model.train(original_df, target=target, epochs=80, batch_size=32)
                print("LSTM model trained on full dataset")
            except Exception as e:
                print(f"LSTM training failed: {e}")
        
        self.cv_results['ensemble'] = {
            'mse': [meta_results['mse']],
            'r2': [meta_results['r2']],
            'mae': [meta_results['mae']]
        }
        
        return {
            'meta_metrics': meta_results,
            'cv_metrics': cv_metrics,
            'weights': self.model_weights
        }
    
    def predict(self, days=7):
        if self.sarima_model is None and self.xgboost_model is None:
            raise ValueError("No base models available. Please train the ensemble first.")
        
        sarima_pred = np.zeros(days)
        if self.sarima_model and self.sarima_model.model_results:
            try:
                preds = self.sarima_model.predict(days=days)
                sarima_pred = np.array([p['prediction'] if p['prediction'] is not None else 0 for p in preds])
            except:
                pass
        
        xgboost_pred = np.zeros(days)
        if self.xgboost_model and self.xgboost_model.model:
            try:
                preds = self.xgboost_model.predict(days=days)
                xgboost_pred = np.array([p['prediction'] if p['prediction'] is not None else 0 for p in preds])
            except:
                pass
        
        lstm_pred = np.zeros(days)
        if self.lstm_model and self.lstm_model.model:
            try:
                preds = self.lstm_model.predict(days=days)
                lstm_pred = np.array([p['prediction'] if p['prediction'] is not None else 0 for p in preds])
            except:
                pass
        
        meta_features = np.column_stack([
            sarima_pred.reshape(-1, 1),
            xgboost_pred.reshape(-1, 1),
            lstm_pred.reshape(-1, 1)
        ])
        
        if self.meta_scaler:
            try:
                meta_features_scaled = self.meta_scaler.transform(meta_features)
                final_predictions = self.meta_learner.predict(meta_features_scaled)
            except:
                w = self.model_weights if self.model_weights else {'sarima': 0.33, 'xgboost': 0.33, 'lstm': 0.34, 'intercept': 0}
                final_predictions = (w['sarima'] * sarima_pred + 
                                     w['xgboost'] * xgboost_pred + 
                                     w['lstm'] * lstm_pred + 
                                     w['intercept'])
        else:
            w = self.model_weights if self.model_weights else {'sarima': 0.33, 'xgboost': 0.33, 'lstm': 0.34, 'intercept': 0}
            final_predictions = (w['sarima'] * sarima_pred + 
                                 w['xgboost'] * xgboost_pred + 
                                 w['lstm'] * lstm_pred + 
                                 w['intercept'])
        
        dates = []
        last_date = datetime.now()
        for i in range(days):
            pred_date = last_date + timedelta(days=i + 1)
            dates.append(pred_date.strftime('%Y-%m-%d'))
        
        return [
            {
                'date': date,
                'prediction': round(float(pred), 2),
                'sarima_pred': round(float(sarima_pred[i]), 2),
                'xgboost_pred': round(float(xgboost_pred[i]), 2),
                'lstm_pred': round(float(lstm_pred[i]), 2)
            }
            for i, (date, pred) in enumerate(zip(dates, final_predictions))
        ]
    
    def save_model(self, city, target):
        self.city = city
        self.target = target
        
        if self.sarima_model:
            try:
                self.sarima_model.save_model(city, target)
            except:
                pass
        
        if self.xgboost_model:
            try:
                self.xgboost_model.save_model(city, target)
            except:
                pass
        
        if self.lstm_model:
            try:
                self.lstm_model.save_model(city, target)
            except:
                pass
        
        meta_filename = f"{city}_{target}_stacking_meta.pkl"
        meta_filepath = os.path.join(self.model_path, meta_filename)
        
        meta_data = {
            'meta_learner': self.meta_learner,
            'meta_scaler': self.meta_scaler,
            'model_weights': self.model_weights,
            'feature_columns': self.feature_columns,
            'cv_results': self.cv_results,
            'target': target,
            'city': city
        }
        
        joblib.dump(meta_data, meta_filepath)
        
        return meta_filepath
    
    def load_model(self, city, target):
        self.city = city
        self.target = target
        
        try:
            self.sarima_model = SARIMAModel(self.config)
            self.sarima_model.load_model(city, target)
        except:
            self.sarima_model = None
        
        try:
            self.xgboost_model = XGBoostModel(self.config)
            self.xgboost_model.load_model(city, target)
        except:
            self.xgboost_model = None
        
        try:
            self.lstm_model = LSTMModel(self.config)
            self.lstm_model.load_model(city, target)
        except:
            self.lstm_model = None
        
        meta_filename = f"{city}_{target}_stacking_meta.pkl"
        meta_filepath = os.path.join(self.model_path, meta_filename)
        
        if not os.path.exists(meta_filepath):
            raise ValueError(f"Meta learner file not found: {meta_filepath}")
        
        meta_data = joblib.load(meta_filepath)
        self.meta_learner = meta_data.get('meta_learner')
        self.meta_scaler = meta_data.get('meta_scaler')
        self.model_weights = meta_data.get('model_weights')
        self.feature_columns = meta_data.get('feature_columns')
        self.cv_results = meta_data.get('cv_results')
        
        return True
