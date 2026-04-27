from flask import Blueprint, request, jsonify, current_app
from app.modules.evaluation import EvaluationManager
from app.modules.mysql_manager import MySQLManager
from app.modules.hive_manager import HiveManager
from app.modules.sql_validator import SQLValidator, ValidationError

evaluation = Blueprint('evaluation', __name__)

@evaluation.route('/metrics/<prediction_id>', methods=['GET'])
def get_evaluation_metrics(prediction_id):
    try:
        if not SQLValidator.validate_uuid(prediction_id):
            return jsonify({'error': f'Invalid prediction ID: {prediction_id}'}), 400
        
        mysql_manager = MySQLManager(current_app.config)
        prediction = mysql_manager.get_prediction_by_id(prediction_id)
        
        if not prediction:
            return jsonify({'error': 'Prediction not found'}), 404
        
        hive_manager = HiveManager(current_app.config)
        actual_data = hive_manager.get_actual_data(
            city=prediction['city'],
            start_date=prediction['prediction_date'],
            target=prediction['target']
        )
        
        eval_manager = EvaluationManager()
        metrics = eval_manager.calculate_metrics(
            actual=actual_data,
            predicted=prediction['predictions']
        )
        
        return jsonify({
            'success': True,
            'prediction_id': prediction_id,
            'metrics': metrics
        })
    except ValidationError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@evaluation.route('/compare', methods=['POST'])
def compare_models():
    try:
        data = request.get_json()
        prediction_ids = data.get('prediction_ids', [])
        
        if len(prediction_ids) < 2:
            return jsonify({'error': 'At least two prediction IDs required'}), 400
        
        for pred_id in prediction_ids:
            if not SQLValidator.validate_uuid(pred_id):
                return jsonify({'error': f'Invalid prediction ID: {pred_id}'}), 400
        
        mysql_manager = MySQLManager(current_app.config)
        eval_manager = EvaluationManager()
        
        comparisons = []
        for pred_id in prediction_ids:
            prediction = mysql_manager.get_prediction_by_id(pred_id)
            if prediction:
                comparisons.append({
                    'prediction_id': pred_id,
                    'city': prediction['city'],
                    'target': prediction['target'],
                    'created_at': prediction['created_at']
                })
        
        return jsonify({
            'success': True,
            'comparisons': comparisons
        })
    except ValidationError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@evaluation.route('/trend/<city>', methods=['GET'])
def get_evaluation_trend(city):
    try:
        target = request.args.get('target', 'temperature')
        limit = request.args.get('limit', 30, type=int)
        
        if not SQLValidator.validate_city(city):
            return jsonify({'error': f'Invalid city: {city}'}), 400
        
        if not SQLValidator.validate_target(target):
            return jsonify({
                'error': f'Invalid target: {target}. Allowed: {SQLValidator.ALLOWED_TARGETS}'
            }), 400
        
        if not SQLValidator.validate_limit(limit, min_val=1, max_val=1000):
            return jsonify({'error': 'Invalid limit. Must be between 1 and 1000'}), 400
        
        mysql_manager = MySQLManager(current_app.config)
        evaluations = mysql_manager.get_evaluation_trend(city, target, limit)
        
        return jsonify({
            'success': True,
            'city': city,
            'target': target,
            'evaluations': evaluations
        })
    except ValidationError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@evaluation.route('/summary', methods=['GET'])
def get_evaluation_summary():
    try:
        city = request.args.get('city')
        target = request.args.get('target')
        
        if city and not SQLValidator.validate_city(city):
            return jsonify({'error': f'Invalid city: {city}'}), 400
        
        if target and not SQLValidator.validate_target(target):
            return jsonify({
                'error': f'Invalid target: {target}. Allowed: {SQLValidator.ALLOWED_TARGETS}'
            }), 400
        
        mysql_manager = MySQLManager(current_app.config)
        summary = mysql_manager.get_evaluation_summary(city, target)
        
        return jsonify({
            'success': True,
            'summary': summary
        })
    except ValidationError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500
