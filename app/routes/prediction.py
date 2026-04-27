from flask import Blueprint, request, jsonify, current_app
from app.modules.prediction_model import PredictionModel
from app.modules.sarima_model import SARIMAModel
from app.modules.xgboost_model import XGBoostModel
from app.modules.stacking_ensemble import StackingEnsemble
from app.modules.hive_manager import HiveManager
from app.modules.mysql_manager import MySQLManager
from app.modules.sql_validator import SQLValidator, ValidationError
import json

try:
    from app.modules.lstm_model import LSTMModel
    LSTM_AVAILABLE = True
except ImportError:
    LSTM_AVAILABLE = False

prediction = Blueprint('prediction', __name__)

def _get_model_by_type(model_type, config):
    if model_type in ['random_forest', 'linear_regression', 'ridge', 'lasso', 'svr']:
        return PredictionModel(config)
    elif model_type == 'sarima':
        return SARIMAModel(config)
    elif model_type == 'xgboost':
        return XGBoostModel(config)
    elif model_type == 'lstm':
        if not LSTM_AVAILABLE:
            raise ImportError("TensorFlow is not installed. LSTM model is not available.")
        return LSTMModel(config)
    elif model_type == 'stacking_ensemble':
        return StackingEnsemble(config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

@prediction.route('/train', methods=['POST'])
def train_model():
    try:
        data = request.get_json()
        table_name = data.get('table_name', 'weather_data')
        city = data.get('city')
        model_type = data.get('model_type', 'random_forest')
        target = data.get('target', 'temperature')
        n_splits = data.get('n_splits', 5)
        
        if not SQLValidator.validate_table_name(table_name):
            return jsonify({'error': f'Invalid table name: {table_name}'}), 400
        
        if not city:
            return jsonify({'error': 'City is required'}), 400
        
        if not SQLValidator.validate_city(city):
            return jsonify({'error': f'Invalid city: {city}'}), 400
        
        if not SQLValidator.validate_model_type(model_type):
            return jsonify({
                'error': f'Invalid model type: {model_type}. Allowed: {SQLValidator.ALLOWED_MODEL_TYPES}'
            }), 400
        
        if not SQLValidator.validate_target(target):
            return jsonify({
                'error': f'Invalid target: {target}. Allowed: {SQLValidator.ALLOWED_TARGETS}'
            }), 400
        
        hive_manager = HiveManager(current_app.config)
        historical_data = hive_manager.get_training_data(table_name, city, target)
        
        if historical_data.empty:
            return jsonify({'error': 'No historical data found for training'}), 400
        
        model = _get_model_by_type(model_type, current_app.config)
        
        use_time_series_cv = data.get('use_time_series_cv', True)
        
        if model_type == 'stacking_ensemble':
            training_result = model.train(historical_data, target, n_splits=n_splits)
        elif model_type == 'lstm':
            epochs = data.get('epochs', 100)
            batch_size = data.get('batch_size', 32)
            training_result = model.train(
                historical_data, target, 
                epochs=epochs, batch_size=batch_size,
                use_time_series_cv=use_time_series_cv, n_splits=n_splits
            )
        elif model_type == 'xgboost':
            training_result = model.train(
                historical_data, target,
                use_time_series_cv=use_time_series_cv, n_splits=n_splits
            )
        elif model_type == 'sarima':
            auto_select = data.get('auto_select', True)
            training_result = model.train(historical_data, target, auto_select=auto_select)
        else:
            training_result = model.train(historical_data, target, model_type)
        
        model_path = model.save_model(city, target)
        
        response_data = {
            'success': True,
            'message': 'Model trained successfully',
            'model_path': model_path,
            'model_type': model_type,
            'target': target,
            'city': city
        }
        
        if model_type == 'stacking_ensemble':
            response_data['training_result'] = {
                'meta_metrics': training_result.get('meta_metrics'),
                'weights': training_result.get('weights')
            }
        else:
            response_data['metrics'] = training_result
        
        return jsonify(response_data)
    except ValidationError as e:
        return jsonify({'error': str(e)}), 400
    except ImportError as e:
        return jsonify({'error': str(e)}), 501
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@prediction.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        city = data.get('city')
        target = data.get('target', 'temperature')
        days = data.get('days', current_app.config.get('PREDICTION_DAYS', 7))
        model_type = data.get('model_type', 'random_forest')
        
        if not city:
            return jsonify({'error': 'City is required'}), 400
        
        if not SQLValidator.validate_city(city):
            return jsonify({'error': f'Invalid city: {city}'}), 400
        
        if not SQLValidator.validate_target(target):
            return jsonify({
                'error': f'Invalid target: {target}. Allowed: {SQLValidator.ALLOWED_TARGETS}'
            }), 400
        
        if not SQLValidator.validate_days(days):
            return jsonify({'error': 'Invalid days. Must be between 1 and 365'}), 400
        
        if not SQLValidator.validate_model_type(model_type):
            return jsonify({
                'error': f'Invalid model type: {model_type}. Allowed: {SQLValidator.ALLOWED_MODEL_TYPES}'
            }), 400
        
        model = _get_model_by_type(model_type, current_app.config)
        model.load_model(city, target)
        
        predictions = model.predict(int(days))
        
        mysql_manager = MySQLManager(current_app.config)
        prediction_id = mysql_manager.save_prediction(city, target, predictions)
        
        response_data = {
            'success': True,
            'prediction_id': prediction_id,
            'city': city,
            'target': target,
            'model_type': model_type,
            'days': days,
            'predictions': predictions
        }
        
        if model_type == 'stacking_ensemble':
            base_predictions = []
            for p in predictions:
                base_predictions.append({
                    'date': p.get('date'),
                    'sarima_pred': p.get('sarima_pred'),
                    'xgboost_pred': p.get('xgboost_pred'),
                    'lstm_pred': p.get('lstm_pred')
                })
            response_data['base_model_predictions'] = base_predictions
            
            if hasattr(model, 'model_weights') and model.model_weights:
                response_data['model_weights'] = model.model_weights
        
        return jsonify(response_data)
    except ValidationError as e:
        return jsonify({'error': str(e)}), 400
    except ImportError as e:
        return jsonify({'error': str(e)}), 501
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@prediction.route('/models', methods=['GET'])
def list_models():
    try:
        model = PredictionModel(current_app.config)
        models = model.list_available_models()
        
        return jsonify({
            'success': True,
            'models': models
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@prediction.route('/history', methods=['GET'])
def prediction_history():
    try:
        city = request.args.get('city')
        limit = request.args.get('limit', 10, type=int)
        
        if city and not SQLValidator.validate_city(city):
            return jsonify({'error': f'Invalid city: {city}'}), 400
        
        if not SQLValidator.validate_limit(limit, min_val=1, max_val=1000):
            return jsonify({'error': 'Invalid limit. Must be between 1 and 1000'}), 400
        
        mysql_manager = MySQLManager(current_app.config)
        history = mysql_manager.get_prediction_history(city, limit)
        
        return jsonify({
            'success': True,
            'history': history
        })
    except ValidationError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@prediction.route('/<prediction_id>', methods=['GET'])
def get_prediction(prediction_id):
    try:
        if not SQLValidator.validate_uuid(prediction_id):
            return jsonify({'error': f'Invalid prediction ID: {prediction_id}'}), 400
        
        mysql_manager = MySQLManager(current_app.config)
        prediction = mysql_manager.get_prediction_by_id(prediction_id)
        
        if prediction:
            return jsonify({
                'success': True,
                'prediction': prediction
            })
        else:
            return jsonify({'error': 'Prediction not found'}), 404
    except ValidationError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500
