import os
from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
from app.modules.hive_manager import HiveManager
from app.modules.hadoop_manager import HadoopManager
from app.modules.sql_validator import SQLValidator, ValidationError

data = Blueprint('data', __name__)

ALLOWED_EXTENSIONS = {'csv', 'txt', 'json', 'parquet'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@data.route('/import', methods=['POST'])
def import_data():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    table_name = request.form.get('table_name', 'weather_data')
    if not SQLValidator.validate_table_name(table_name):
        return jsonify({'error': f'Invalid table name: {table_name}. Must be alphanumeric with underscores'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        upload_folder = current_app.config['UPLOAD_FOLDER']
        
        if not os.path.exists(upload_folder):
            os.makedirs(upload_folder)
        
        local_path = os.path.join(upload_folder, filename)
        file.save(local_path)
        
        try:
            hadoop_manager = HadoopManager(current_app.config)
            hive_manager = HiveManager(current_app.config)
            
            hdfs_path = f'/weather_data/{filename}'
            if not SQLValidator.validate_hdfs_path(hdfs_path):
                return jsonify({'error': 'Invalid HDFS path'}), 400
            
            hadoop_manager.upload_file(local_path, hdfs_path)
            
            hive_manager.create_weather_table(table_name)
            hive_manager.load_data(hdfs_path, table_name)
            
            return jsonify({
                'success': True,
                'message': 'Data imported successfully',
                'filename': filename,
                'hdfs_path': hdfs_path,
                'table_name': table_name
            })
        except ValidationError as e:
            return jsonify({'error': str(e)}), 400
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'File type not allowed'}), 400

@data.route('/list', methods=['GET'])
def list_data():
    try:
        hive_manager = HiveManager(current_app.config)
        tables = hive_manager.list_tables()
        
        return jsonify({
            'success': True,
            'tables': tables
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@data.route('/preview/<table_name>', methods=['GET'])
def preview_data(table_name):
    if not SQLValidator.validate_table_name(table_name):
        return jsonify({'error': f'Invalid table name: {table_name}'}), 400
    
    limit = request.args.get('limit', 10, type=int)
    if not SQLValidator.validate_limit(limit, min_val=1, max_val=1000):
        return jsonify({'error': 'Invalid limit. Must be between 1 and 1000'}), 400
    
    try:
        hive_manager = HiveManager(current_app.config)
        data = hive_manager.preview_table(table_name, limit)
        
        return jsonify({
            'success': True,
            'data': data
        })
    except ValidationError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@data.route('/stats/<table_name>', methods=['GET'])
def get_statistics(table_name):
    if not SQLValidator.validate_table_name(table_name):
        return jsonify({'error': f'Invalid table name: {table_name}'}), 400
    
    try:
        hive_manager = HiveManager(current_app.config)
        stats = hive_manager.get_table_statistics(table_name)
        
        return jsonify({
            'success': True,
            'statistics': stats
        })
    except ValidationError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500
