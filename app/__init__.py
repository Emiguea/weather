from flask import Flask
from config.config import config

def create_app(config_name='default'):
    app = Flask(__name__)
    app.config.from_object(config[config_name])
    
    from app.routes.main import main as main_blueprint
    app.register_blueprint(main_blueprint)
    
    from app.routes.data import data as data_blueprint
    app.register_blueprint(data_blueprint, url_prefix='/data')
    
    from app.routes.visualization import visualization as visualization_blueprint
    app.register_blueprint(visualization_blueprint, url_prefix='/visualization')
    
    from app.routes.prediction import prediction as prediction_blueprint
    app.register_blueprint(prediction_blueprint, url_prefix='/prediction')
    
    from app.routes.evaluation import evaluation as evaluation_blueprint
    app.register_blueprint(evaluation_blueprint, url_prefix='/evaluation')
    
    return app
