import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'weather-prediction-secret-key-2024'
    
    MYSQL_HOST = os.environ.get('MYSQL_HOST') or 'localhost'
    MYSQL_PORT = int(os.environ.get('MYSQL_PORT', 3306))
    MYSQL_USER = os.environ.get('MYSQL_USER') or 'root'
    MYSQL_PASSWORD = os.environ.get('MYSQL_PASSWORD') or ''
    MYSQL_DATABASE = os.environ.get('MYSQL_DATABASE') or 'weather_prediction'
    
    HIVE_HOST = os.environ.get('HIVE_HOST') or 'localhost'
    HIVE_PORT = int(os.environ.get('HIVE_PORT', 10000))
    HIVE_DATABASE = os.environ.get('HIVE_DATABASE') or 'weather_db'
    
    HADOOP_HOST = os.environ.get('HADOOP_HOST') or 'localhost'
    HADOOP_PORT = int(os.environ.get('HADOOP_PORT', 9000))
    HADOOP_WEBHDFS_PORT = int(os.environ.get('HADOOP_WEBHDFS_PORT', 50070))
    
    UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'uploads')
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024
    
    MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    
    PREDICTION_DAYS = 7
    
    DEBUG = True
    TESTING = False


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False


config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}
