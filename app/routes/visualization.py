from flask import Blueprint, request, jsonify, current_app
from app.modules.visualization import VisualizationManager
from app.modules.hive_manager import HiveManager

visualization = Blueprint('visualization', __name__)

@visualization.route('/temperature/trend', methods=['GET'])
def temperature_trend():
    try:
        table_name = request.args.get('table_name', 'weather_data')
        start_date = request.args.get('start_date')
        end_date = request.args.get('end_date')
        city = request.args.get('city')
        
        hive_manager = HiveManager(current_app.config)
        data = hive_manager.get_temperature_trend(table_name, start_date, end_date, city)
        
        viz_manager = VisualizationManager()
        chart_data = viz_manager.prepare_temperature_chart(data)
        
        return jsonify({
            'success': True,
            'chart_data': chart_data
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@visualization.route('/precipitation/trend', methods=['GET'])
def precipitation_trend():
    try:
        table_name = request.args.get('table_name', 'weather_data')
        start_date = request.args.get('start_date')
        end_date = request.args.get('end_date')
        city = request.args.get('city')
        
        hive_manager = HiveManager(current_app.config)
        data = hive_manager.get_precipitation_trend(table_name, start_date, end_date, city)
        
        viz_manager = VisualizationManager()
        chart_data = viz_manager.prepare_precipitation_chart(data)
        
        return jsonify({
            'success': True,
            'chart_data': chart_data
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@visualization.route('/monthly/avg', methods=['GET'])
def monthly_average():
    try:
        table_name = request.args.get('table_name', 'weather_data')
        year = request.args.get('year', type=int)
        
        hive_manager = HiveManager(current_app.config)
        data = hive_manager.get_monthly_average(table_name, year)
        
        viz_manager = VisualizationManager()
        chart_data = viz_manager.prepare_monthly_chart(data)
        
        return jsonify({
            'success': True,
            'chart_data': chart_data
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@visualization.route('/city/comparison', methods=['GET'])
def city_comparison():
    try:
        table_name = request.args.get('table_name', 'weather_data')
        cities = request.args.getlist('cities')
        metric = request.args.get('metric', 'temperature')
        
        hive_manager = HiveManager(current_app.config)
        data = hive_manager.get_city_comparison(table_name, cities, metric)
        
        viz_manager = VisualizationManager()
        chart_data = viz_manager.prepare_comparison_chart(data, metric)
        
        return jsonify({
            'success': True,
            'chart_data': chart_data
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@visualization.route('/heatmap', methods=['GET'])
def heatmap():
    try:
        table_name = request.args.get('table_name', 'weather_data')
        metric = request.args.get('metric', 'temperature')
        
        hive_manager = HiveManager(current_app.config)
        data = hive_manager.get_heatmap_data(table_name, metric)
        
        viz_manager = VisualizationManager()
        chart_data = viz_manager.prepare_heatmap(data)
        
        return jsonify({
            'success': True,
            'chart_data': chart_data
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
