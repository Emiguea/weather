import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')


class SARIMAModel:
    def __init__(self, config):
        self.config = config
        self.model_path = config.get('MODEL_PATH', './models')
        self.model = None
        self.model_results = None
        self.target = None
        self.city = None
        self.scaler = None
        self.feature_columns = None
        self.last_values = None
        self.order = (1, 1, 1)
        self.seasonal_order = (1, 1, 1, 7)
        
        if not os.path.exists(self.model_path):
            os.makedirs(self.model_path)
    
    def _check_stationarity(self, series):
        result = adfuller(series.dropna())
        p_value = result[1]
        return p_value < 0.05
    
    def _differencing(self, series, d=1):
        return series.diff(d).dropna()
    
    def _prepare_features(self, df, target_column):
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')
        df.set_index('date', inplace=True)
        
        target_series = df[target_column].astype(float)
        
        if not self._check_stationarity(target_series):
            d = 1
            while d <= 2:
                diff_series = self._differencing(target_series, d)
                if self._check_stationarity(diff_series):
                    break
                d += 1
        
        return target_series, df
    
    def _auto_select_order(self, series, max_p=3, max_d=2, max_q=3,
                           max_P=2, max_D=1, max_Q=2, m=7):
        best_aic = float('inf')
        best_order = None
        best_seasonal_order = None
        
        series = series.dropna()
        if len(series) < 30:
            return (1, 1, 1), (1, 1, 1, m)
        
        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    for P in range(max_P + 1):
                        for D in range(max_D + 1):
                            for Q in range(max_Q + 1):
                                try:
                                    model = SARIMAX(
                                        series,
                                        order=(p, d, q),
                                        seasonal_order=(P, D, Q, m),
                                        enforce_stationarity=False,
                                        enforce_invertibility=False
                                    )
                                    results = model.fit(disp=False, maxiter=100)
                                    if results.aic < best_aic:
                                        best_aic = results.aic
                                        best_order = (p, d, q)
                                        best_seasonal_order = (P, D, Q, m)
                                except:
                                    continue
        
        if best_order is None:
            best_order = (1, 1, 1)
            best_seasonal_order = (1, 1, 1, m)
        
        return best_order, best_seasonal_order
    
    def train(self, df, target='temperature', auto_select=True):
        if df.empty:
            raise ValueError("No data provided for training")
        
        self.target = target
        
        target_series, processed_df = self._prepare_features(df, target)
        
        if len(target_series) < 10:
            raise ValueError("Not enough data for SARIMA training. Need at least 10 data points.")
        
        train_size = int(len(target_series) * 0.8)
        train_series = target_series[:train_size]
        test_series = target_series[train_size:]
        
        if auto_select and len(train_series) >= 50:
            try:
                self.order, self.seasonal_order = self._auto_select_order(train_series)
            except:
                self.order = (1, 1, 1)
                self.seasonal_order = (1, 1, 1, 7)
        
        try:
            self.model = SARIMAX(
                train_series,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            self.model_results = self.model.fit(disp=False, maxiter=200)
        except Exception as e:
            self.order = (1, 0, 0)
            self.seasonal_order = (0, 0, 0, 7)
            self.model = SARIMAX(
                train_series,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            self.model_results = self.model.fit(disp=False, maxiter=200)
        
        n_test = len(test_series)
        predictions = self.model_results.get_forecast(steps=n_test)
        y_pred = predictions.predicted_mean
        
        y_pred = y_pred.reindex(test_series.index)
        mask = ~y_pred.isna() & ~test_series.isna()
        y_pred_clean = y_pred[mask]
        y_test_clean = test_series[mask]
        
        if len(y_pred_clean) > 0 and len(y_test_clean) > 0:
            mse = mean_squared_error(y_test_clean, y_pred_clean)
            r2 = r2_score(y_test_clean, y_pred_clean)
        else:
            mse = float('nan')
            r2 = float('nan')
        
        try:
            full_model = SARIMAX(
                target_series,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            self.model_results = full_model.fit(disp=False, maxiter=200)
            self.model = full_model
        except:
            pass
        
        self.last_values = target_series.tail(30)
        
        print(f"SARIMA Model training completed. Order: {self.order}, Seasonal Order: {self.seasonal_order}")
        print(f"MSE: {mse:.4f}, R2: {r2:.4f}")
        
        return {'mse': float(mse), 'r2': float(r2), 'order': self.order, 'seasonal_order': self.seasonal_order}
    
    def predict(self, days=7):
        if self.model_results is None:
            raise ValueError("No model loaded. Please train or load a model first.")
        
        predictions = []
        dates = []
        last_date = datetime.now()
        
        try:
            forecast = self.model_results.get_forecast(steps=days)
            pred_values = forecast.predicted_mean.values
        except Exception as e:
            if self.last_values is not None:
                last_mean = self.last_values.mean()
                pred_values = [last_mean] * days
            else:
                pred_values = [0] * days
        
        for i in range(days):
            pred_date = last_date + timedelta(days=i + 1)
            dates.append(pred_date.strftime('%Y-%m-%d'))
            prediction = round(float(pred_values[i]), 2)
            predictions.append(prediction)
        
        return [
            {'date': date, 'prediction': pred}
            for date, pred in zip(dates, predictions)
        ]
    
    def predict_for_stacking(self, X):
        if self.model_results is None:
            raise ValueError("No model loaded. Please train or load a model first.")
        
        try:
            n_samples = len(X) if hasattr(X, '__len__') else 1
            forecast = self.model_results.get_forecast(steps=n_samples)
            predictions = forecast.predicted_mean.values
            return predictions.reshape(-1, 1)
        except:
            return np.zeros((len(X) if hasattr(X, '__len__') else 1, 1))
    
    def save_model(self, city, target):
        if self.model_results is None:
            raise ValueError("No model to save")
        
        self.city = city
        model_filename = f"{city}_{target}_sarima_model.pkl"
        config_filename = f"{city}_{target}_sarima_config.pkl"
        
        model_filepath = os.path.join(self.model_path, model_filename)
        config_filepath = os.path.join(self.model_path, config_filename)
        
        joblib.dump(self.model_results, model_filepath)
        
        config = {
            'order': self.order,
            'seasonal_order': self.seasonal_order,
            'target': self.target,
            'city': self.city,
            'last_values': self.last_values
        }
        joblib.dump(config, config_filepath)
        
        return model_filepath
    
    def load_model(self, city, target):
        model_filename = f"{city}_{target}_sarima_model.pkl"
        config_filename = f"{city}_{target}_sarima_config.pkl"
        
        model_filepath = os.path.join(self.model_path, model_filename)
        config_filepath = os.path.join(self.model_path, config_filename)
        
        if not os.path.exists(model_filepath):
            raise ValueError(f"Model file not found: {model_filepath}")
        
        self.city = city
        self.target = target
        self.model_results = joblib.load(model_filepath)
        
        if os.path.exists(config_filepath):
            config = joblib.load(config_filepath)
            self.order = config.get('order', (1, 1, 1))
            self.seasonal_order = config.get('seasonal_order', (1, 1, 1, 7))
            self.last_values = config.get('last_values')
        
        return True
