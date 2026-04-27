import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model, Model
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Bidirectional
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


class LSTMModel:
    def __init__(self, config):
        self.config = config
        self.model_path = config.get('MODEL_PATH', './models')
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        self.target = None
        self.city = None
        self.feature_columns = None
        self.sequence_length = 30
        self.last_sequence = None
        
        if not os.path.exists(self.model_path):
            os.makedirs(self.model_path)
    
    def _create_time_features(self, df):
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        df['day_of_year'] = df['date'].dt.dayofyear / 366.0
        df['day_of_week'] = df['date'].dt.dayofweek / 6.0
        df['month'] = df['date'].dt.month / 12.0
        df['quarter'] = df['date'].dt.quarter / 4.0
        
        return df
    
    def _create_lag_features(self, df, target_column, lag_days=7):
        df = df.copy()
        for i in range(1, lag_days + 1):
            df[f'{target_column}_lag_{i}'] = df[target_column].shift(i)
        
        for window in [3, 7]:
            df[f'{target_column}_rolling_mean_{window}'] = df[target_column].shift(1).rolling(window=window).mean()
            df[f'{target_column}_rolling_std_{window}'] = df[target_column].shift(1).rolling(window=window).std()
        
        return df
    
    def _prepare_features(self, df, target_column):
        df = self._create_time_features(df)
        df = self._create_lag_features(df, target_column)
        
        feature_columns = [
            'day_of_year', 'day_of_week', 'month', 'quarter'
        ]
        
        for i in range(1, 8):
            col = f'{target_column}_lag_{i}'
            if col in df.columns:
                feature_columns.append(col)
        
        for window in [3, 7]:
            for stat in ['mean', 'std']:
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
        
        X = df[self.feature_columns].values
        y = df[target_column].values.reshape(-1, 1)
        
        return X, y, df
    
    def _create_sequences(self, X, y, sequence_length):
        X_seq, y_seq = [], []
        
        for i in range(sequence_length, len(X)):
            X_seq.append(X[i-sequence_length:i])
            y_seq.append(y[i])
        
        return np.array(X_seq), np.array(y_seq)
    
    def _build_model(self, input_shape):
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is not installed. Please install tensorflow to use LSTM model.")
        
        inputs = Input(shape=input_shape)
        
        x = Bidirectional(LSTM(units=128, return_sequences=True))(inputs)
        x = Dropout(0.2)(x)
        
        x = Bidirectional(LSTM(units=64, return_sequences=True))(x)
        x = Dropout(0.2)(x)
        
        x = LSTM(units=32, return_sequences=False)(x)
        x = Dropout(0.2)(x)
        
        x = Dense(units=64, activation='relu')(x)
        x = Dropout(0.1)(x)
        
        x = Dense(units=32, activation='relu')(x)
        
        outputs = Dense(units=1)(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
        
        return model
    
    def train(self, df, target='temperature', epochs=100, batch_size=32):
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is not installed. Please install tensorflow to use LSTM model.")
        
        if df.empty:
            raise ValueError("No data provided for training")
        
        self.target = target
        
        X, y, processed_df = self._prepare_features(df, target)
        
        if len(X) < self.sequence_length + 10:
            raise ValueError(f"Not enough data for LSTM training. Need at least {self.sequence_length + 10} data points.")
        
        X_scaled = self.scaler.fit_transform(X)
        y_scaled = self.target_scaler.fit_transform(y)
        
        X_seq, y_seq = self._create_sequences(X_scaled, y_scaled, self.sequence_length)
        
        train_size = int(len(X_seq) * 0.8)
        X_train, X_test = X_seq[:train_size], X_seq[train_size:]
        y_train, y_test = y_seq[:train_size], y_seq[train_size:]
        
        self.model = self._build_model((self.sequence_length, X_train.shape[2]))
        
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=0
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=0.0001,
            verbose=0
        )
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            callbacks=[early_stopping, reduce_lr],
            verbose=0
        )
        
        y_pred_scaled = self.model.predict(X_test, verbose=0)
        y_pred = self.target_scaler.inverse_transform(y_pred_scaled)
        y_test_original = self.target_scaler.inverse_transform(y_test)
        
        mse = mean_squared_error(y_test_original, y_pred)
        r2 = r2_score(y_test_original, y_pred)
        
        self.last_sequence = X_scaled[-self.sequence_length:]
        
        print(f"LSTM Model training completed. MSE: {mse:.4f}, R2: {r2:.4f}")
        
        return {'mse': float(mse), 'r2': float(r2)}
    
    def predict(self, days=7):
        if self.model is None:
            raise ValueError("No model loaded. Please train or load a model first.")
        
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is not installed.")
        
        predictions = []
        dates = []
        last_date = datetime.now()
        
        if self.last_sequence is None:
            raise ValueError("No sequence data available for prediction")
        
        current_sequence = self.last_sequence.copy()
        
        for i in range(days):
            pred_date = last_date + timedelta(days=i + 1)
            dates.append(pred_date.strftime('%Y-%m-%d'))
            
            input_seq = np.expand_dims(current_sequence, axis=0)
            pred_scaled = self.model.predict(input_seq, verbose=0)
            prediction = self.target_scaler.inverse_transform(pred_scaled)[0][0]
            predictions.append(round(float(prediction), 2))
            
            new_row = current_sequence[-1].copy()
            if self.feature_columns and f'{self.target}_lag_1' in self.feature_columns:
                lag_idx = self.feature_columns.index(f'{self.target}_lag_1')
                new_row[lag_idx] = pred_scaled[0][0]
            
            current_sequence = np.vstack([current_sequence[1:], new_row])
        
        return [
            {'date': date, 'prediction': pred}
            for date, pred in zip(dates, predictions)
        ]
    
    def predict_for_stacking(self, X):
        if self.model is None:
            raise ValueError("No model loaded. Please train or load a model first.")
        
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is not installed.")
        
        X_scaled = self.scaler.transform(X)
        
        if len(X_scaled) < self.sequence_length:
            padding = np.zeros((self.sequence_length - len(X_scaled), X_scaled.shape[1]))
            X_scaled_padded = np.vstack([padding, X_scaled])
            X_seq = np.expand_dims(X_scaled_padded, axis=0)
        else:
            X_seq, _ = self._create_sequences(X_scaled, np.zeros((len(X_scaled), 1)), self.sequence_length)
        
        if len(X_seq) == 0:
            return np.zeros((len(X), 1))
        
        y_pred_scaled = self.model.predict(X_seq, verbose=0)
        y_pred = self.target_scaler.inverse_transform(y_pred_scaled)
        
        if len(y_pred) < len(X):
            padding = np.zeros((len(X) - len(y_pred), 1))
            y_pred = np.vstack([padding, y_pred])
        
        return y_pred
    
    def save_model(self, city, target):
        if self.model is None:
            raise ValueError("No model to save")
        
        self.city = city
        model_filename = f"{city}_{target}_lstm_model.h5"
        scaler_filename = f"{city}_{target}_lstm_scaler.pkl"
        target_scaler_filename = f"{city}_{target}_lstm_target_scaler.pkl"
        config_filename = f"{city}_{target}_lstm_config.pkl"
        
        model_filepath = os.path.join(self.model_path, model_filename)
        scaler_filepath = os.path.join(self.model_path, scaler_filename)
        target_scaler_filepath = os.path.join(self.model_path, target_scaler_filename)
        config_filepath = os.path.join(self.model_path, config_filename)
        
        self.model.save(model_filepath)
        
        joblib.dump(self.scaler, scaler_filepath)
        joblib.dump(self.target_scaler, target_scaler_filepath)
        
        config = {
            'feature_columns': self.feature_columns,
            'sequence_length': self.sequence_length,
            'target': self.target,
            'city': self.city,
            'last_sequence': self.last_sequence
        }
        joblib.dump(config, config_filepath)
        
        return model_filepath
    
    def load_model(self, city, target):
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is not installed.")
        
        model_filename = f"{city}_{target}_lstm_model.h5"
        scaler_filename = f"{city}_{target}_lstm_scaler.pkl"
        target_scaler_filename = f"{city}_{target}_lstm_target_scaler.pkl"
        config_filename = f"{city}_{target}_lstm_config.pkl"
        
        model_filepath = os.path.join(self.model_path, model_filename)
        scaler_filepath = os.path.join(self.model_path, scaler_filename)
        target_scaler_filepath = os.path.join(self.model_path, target_scaler_filename)
        config_filepath = os.path.join(self.model_path, config_filename)
        
        if not os.path.exists(model_filepath):
            raise ValueError(f"Model file not found: {model_filepath}")
        
        self.city = city
        self.target = target
        self.model = load_model(model_filepath)
        
        if os.path.exists(scaler_filepath):
            self.scaler = joblib.load(scaler_filepath)
        
        if os.path.exists(target_scaler_filepath):
            self.target_scaler = joblib.load(target_scaler_filepath)
        
        if os.path.exists(config_filepath):
            config = joblib.load(config_filepath)
            self.feature_columns = config.get('feature_columns')
            self.sequence_length = config.get('sequence_length', 30)
            self.last_sequence = config.get('last_sequence')
        
        return True
