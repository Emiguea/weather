from flask import Blueprint, request, jsonify, current_app
from app.modules.visualization import VisualizationManager
from app.modules.hive_manager import HiveManager
from app.modules.sql_validator import SQLValidator, ValidationError

visualization = Blueprint('visualization', __name__)

@visualization.route('/temperature/trend', methods=['GET'])
def temperature_trend():
    table_name = request.args.get('table_name', 'weather_data')
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    city = request.args.get('city')
    
    if not SQLValidator.validate_table_name(table_name):
        return jsonify({'error': f'Invalid table name: {table_name}'}), 400
    
    if start_date and not SQLValidator.validate_date(start_date):
        return jsonify({'error': f'Invalid start date: {start_date}. Expected format: YYYY-MM-DD'}), 400
    
    if end_date and not SQLValidator.validate_date(end_date):
        return jsonify({'error': f'Invalid end date: {end_date}. Expected format: YYYY-MM-DD'}), 400
    
    if city and not SQLValidator.validate_city(city):
        return jsonify({'error': f'Invalid city: {city}'}), 400
    
    try:
        hive_manager = HiveManager(current_app.config)
        data = hive_manager.get_temperature_trend(table_name, start_date, end_date, city)
        
        viz_manager = VisualizationManager()
        chart_data = viz_manager.prepare_temperature_chart(data)
        
        return jsonify({
            'success': True,
            'chart_data': chart_data
        })
    except ValidationError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@visualization.route('/precipitation/trend', methods=['GET'])
def precipitation_trend():
    table_name = request.args.get('table_name', 'weather_data')
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    city = request.args.get('city')
    
    if not SQLValidator.validate_table_name(table_name):
        return jsonify({'error': f'Invalid table name: {table_name}'}), 400
    
    if start_date and not SQLValidator.validate_date(start_date):
        return jsonify({'error': f'Invalid start date: {start_date}. Expected format: YYYY-MM-DD'}), 400
    
    if end_date and not SQLValidator.validate_date(end_date):
        return jsonify({'error': f'Invalid end date: {end_date}. Expected format: YYYY-MM-DD'}), 400
    
    if city and not SQLValidator.validate_city(city):
        return jsonify({'error': f'Invalid city: {city}'}), 400
    
    try:
        hive_manager = HiveManager(current_app.config)
        data = hive_manager.get_precipitation_trend(table_name, start_date, end_date, city)
        
        viz_manager = VisualizationManager()
        chart_data = viz_manager.prepare_precipitation_chart(data)
        
        return jsonify({
            'success': True,
            'chart_data': chart_data
        })
    except ValidationError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@visualization.route('/monthly/avg', methods=['GET'])
def monthly_average():
    table_name = request.args.get('table_name', 'weather_data')
    year = request.args.get('year', type=int)
    
    if not SQLValidator.validate_table_name(table_name):
        return jsonify({'error': f'Invalid table name: {table_name}'}), 400
    
    if year is not None and not SQLValidator.validate_year(year):
        return jsonify({'error': f'Invalid year: {year}. Must be between 1900 and 2100'}), 400
    
    try:
        hive_manager = HiveManager(current_app.config)
        data = hive_manager.get_monthly_average(table_name, year)
        
        viz_manager = VisualizationManager()
        chart_data = viz_manager.prepare_monthly_chart(data)
        
        return jsonify({
            'success': True,
            'chart_data': chart_data
        })
    except ValidationError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@visualization.route('/city/comparison', methods=['GET'])
def city_comparison():
    table_name = request.args.get('table_name', 'weather_data')
    cities = request.args.getlist('cities')
    metric = request.args.get('metric', 'temperature')
    
    if not SQLValidator.validate_table_name(table_name):
        return jsonify({'error': f'Invalid table name: {table_name}'}), 400
    
    if not cities or len(cities) == 0:
        return jsonify({'error': 'At least one city is required'}), 400
    
    if not SQLValidator.validate_cities(cities):
        return jsonify({'error': 'Invalid city name(s)'}), 400
    
    if not SQLValidator.validate_metric(metric):
        return jsonify({'error': f'Invalid metric: {metric}. Allowed: {SQLValidator.ALLOWED_METRICS}'}), 400
    
    try:
        hive_manager = HiveManager(current_app.config)
        data = hive_manager.get_city_comparison(table_name, cities, metric)
        
        viz_manager = VisualizationManager()
        chart_data = viz_manager.prepare_comparison_chart(data, metric)
        
        return jsonify({
            'success': True,
            'chart_data': chart_data
        })
    except ValidationError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@visualization.route('/heatmap', methods=['GET'])
def heatmap():
    table_name = request.args.get('table_name', 'weather_data')
    metric = request.args.get('metric', 'temperature')
    
    if not SQLValidator.validate_table_name(table_name):
        return jsonify({'error': f'Invalid table name: {table_name}'}), 400
    
    if not SQLValidator.validate_metric(metric):
        return jsonify({'error': f'Invalid metric: {metric}. Allowed: {SQLValidator.ALLOWED_METRICS}'}), 400
    
    try:
        hive_manager = HiveManager(current_app.config)
        data = hive_manager.get_heatmap_data(table_name, metric)
        
        viz_manager = VisualizationManager()
        chart_data = viz_manager.prepare_heatmap(data)
        
        return jsonify({
            'success': True,
            'chart_data': chart_data
        })
    except ValidationError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500
