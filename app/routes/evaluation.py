from flask import Blueprint, request, jsonify, current_app
from app.modules.evaluation import EvaluationManager
from app.modules.mysql_manager import MySQLManager
from app.modules.hive_manager import HiveManager

evaluation = Blueprint('evaluation', __name__)

@evaluation.route('/metrics/<prediction_id>', methods=['GET'])
def get_evaluation_metrics(prediction_id):
    try:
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
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@evaluation.route('/compare', methods=['POST'])
def compare_models():
    try:
        data = request.get_json()
        prediction_ids = data.get('prediction_ids', [])
        
        if len(prediction_ids) < 2:
            return jsonify({'error': 'At least two prediction IDs required'}), 400
        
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
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@evaluation.route('/trend/<city>', methods=['GET'])
def get_evaluation_trend(city):
    try:
        target = request.args.get('target', 'temperature')
        limit = request.args.get('limit', 30, type=int)
        
        mysql_manager = MySQLManager(current_app.config)
        evaluations = mysql_manager.get_evaluation_trend(city, target, limit)
        
        return jsonify({
            'success': True,
            'city': city,
            'target': target,
            'evaluations': evaluations
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@evaluation.route('/summary', methods=['GET'])
def get_evaluation_summary():
    try:
        city = request.args.get('city')
        target = request.args.get('target')
        
        mysql_manager = MySQLManager(current_app.config)
        summary = mysql_manager.get_evaluation_summary(city, target)
        
        return jsonify({
            'success': True,
            'summary': summary
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
