from flask import Blueprint, request, jsonify, current_app
from app.modules.prediction_model import PredictionModel
from app.modules.hive_manager import HiveManager
from app.modules.mysql_manager import MySQLManager
import json

prediction = Blueprint('prediction', __name__)

@prediction.route('/train', methods=['POST'])
def train_model():
    try:
        data = request.get_json()
        table_name = data.get('table_name', 'weather_data')
        city = data.get('city')
        model_type = data.get('model_type', 'random_forest')
        target = data.get('target', 'temperature')
        
        hive_manager = HiveManager(current_app.config)
        historical_data = hive_manager.get_training_data(table_name, city, target)
        
        model = PredictionModel(current_app.config)
        model.train(historical_data, target, model_type)
        
        model_path = model.save_model(city, target)
        
        return jsonify({
            'success': True,
            'message': 'Model trained successfully',
            'model_path': model_path,
            'model_type': model_type,
            'target': target,
            'city': city
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@prediction.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        city = data.get('city')
        target = data.get('target', 'temperature')
        days = data.get('days', current_app.config['PREDICTION_DAYS'])
        
        model = PredictionModel(current_app.config)
        model.load_model(city, target)
        
        predictions = model.predict(days)
        
        mysql_manager = MySQLManager(current_app.config)
        prediction_id = mysql_manager.save_prediction(city, target, predictions)
        
        return jsonify({
            'success': True,
            'prediction_id': prediction_id,
            'city': city,
            'target': target,
            'days': days,
            'predictions': predictions
        })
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
        
        mysql_manager = MySQLManager(current_app.config)
        history = mysql_manager.get_prediction_history(city, limit)
        
        return jsonify({
            'success': True,
            'history': history
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@prediction.route('/<prediction_id>', methods=['GET'])
def get_prediction(prediction_id):
    try:
        mysql_manager = MySQLManager(current_app.config)
        prediction = mysql_manager.get_prediction_by_id(prediction_id)
        
        if prediction:
            return jsonify({
                'success': True,
                'prediction': prediction
            })
        else:
            return jsonify({'error': 'Prediction not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500
