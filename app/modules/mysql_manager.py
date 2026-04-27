import json
import uuid
from datetime import datetime
from app.modules.sql_validator import SQLValidator, ValidationError

try:
    import pymysql
    from pymysql.cursors import DictCursor
except ImportError:
    pymysql = None


class MySQLManager:
    ALLOWED_DATABASES = {'weather_prediction'}
    
    def __init__(self, config):
        self.config = config
        self.host = config.get('MYSQL_HOST', 'localhost')
        self.port = config.get('MYSQL_PORT', 3306)
        self.user = config.get('MYSQL_USER', 'root')
        self.password = config.get('MYSQL_PASSWORD', '')
        self.database = config.get('MYSQL_DATABASE', 'weather_prediction')
        self.connection = None
        
        if not SQLValidator.TABLE_NAME_PATTERN.match(self.database):
            raise ValidationError(f"Invalid database name: {self.database}")
        
        if pymysql:
            self._init_database()
    
    def _get_connection(self, use_database=True):
        if pymysql is None:
            return None
        
        try:
            if use_database:
                return pymysql.connect(
                    host=self.host,
                    port=self.port,
                    user=self.user,
                    password=self.password,
                    database=self.database,
                    cursorclass=DictCursor,
                    charset='utf8mb4'
                )
            else:
                return pymysql.connect(
                    host=self.host,
                    port=self.port,
                    user=self.user,
                    password=self.password,
                    cursorclass=DictCursor,
                    charset='utf8mb4'
                )
        except Exception as e:
            print(f"Warning: Could not connect to MySQL: {e}")
            return None
    
    def _init_database(self):
        conn = self._get_connection(use_database=False)
        if conn is None:
            return
        
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "CREATE DATABASE IF NOT EXISTS {} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci".format(
                        self.database
                    )
                )
            conn.commit()
            
            conn.close()
            conn = self._get_connection(use_database=True)
            
            if conn:
                with conn.cursor() as cursor:
                    cursor.execute("""
                        CREATE TABLE IF NOT EXISTS predictions (
                            id VARCHAR(36) PRIMARY KEY,
                            city VARCHAR(100) NOT NULL,
                            target VARCHAR(50) NOT NULL,
                            prediction_date DATE NOT NULL,
                            days INT NOT NULL,
                            predictions JSON NOT NULL,
                            model_type VARCHAR(50),
                            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                            INDEX idx_city (city),
                            INDEX idx_target (target),
                            INDEX idx_created_at (created_at)
                        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                    """)
                    
                    cursor.execute("""
                        CREATE TABLE IF NOT EXISTS evaluations (
                            id VARCHAR(36) PRIMARY KEY,
                            prediction_id VARCHAR(36) NOT NULL,
                            city VARCHAR(100) NOT NULL,
                            target VARCHAR(50) NOT NULL,
                            mae DOUBLE,
                            mse DOUBLE,
                            rmse DOUBLE,
                            r2_score DOUBLE,
                            mape DOUBLE,
                            evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                            FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE CASCADE,
                            INDEX idx_prediction_id (prediction_id),
                            INDEX idx_city_target (city, target)
                        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                    """)
                    
                    cursor.execute("""
                        CREATE TABLE IF NOT EXISTS model_info (
                            id VARCHAR(36) PRIMARY KEY,
                            city VARCHAR(100) NOT NULL,
                            target VARCHAR(50) NOT NULL,
                            model_type VARCHAR(50) NOT NULL,
                            model_path VARCHAR(500),
                            training_samples INT,
                            mse DOUBLE,
                            r2_score DOUBLE,
                            trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                            INDEX idx_city_target (city, target)
                        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                    """)
                
                conn.commit()
        except Exception as e:
            print(f"Warning: Could not initialize database: {e}")
        finally:
            if conn:
                conn.close()
    
    def save_prediction(self, city, target, predictions, model_type=None):
        if not SQLValidator.validate_city(city):
            raise ValidationError(f"Invalid city: {city}")
        
        if not SQLValidator.validate_target(target):
            raise ValidationError(f"Invalid target: {target}")
        
        if model_type and not SQLValidator.validate_model_type(model_type):
            raise ValidationError(f"Invalid model type: {model_type}")
        
        conn = self._get_connection()
        if conn is None:
            return str(uuid.uuid4())
        
        try:
            prediction_id = str(uuid.uuid4())
            prediction_date = datetime.now().strftime('%Y-%m-%d')
            days = len(predictions)
            predictions_json = json.dumps(predictions, ensure_ascii=False)
            
            with conn.cursor() as cursor:
                cursor.execute("""
                    INSERT INTO predictions (id, city, target, prediction_date, days, predictions, model_type)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                """, (prediction_id, city, target, prediction_date, days, predictions_json, model_type))
            
            conn.commit()
            return prediction_id
        except Exception as e:
            print(f"Error saving prediction: {e}")
            return str(uuid.uuid4())
        finally:
            if conn:
                conn.close()
    
    def get_prediction_by_id(self, prediction_id):
        if not SQLValidator.validate_uuid(prediction_id):
            raise ValidationError(f"Invalid prediction ID: {prediction_id}")
        
        conn = self._get_connection()
        if conn is None:
            return None
        
        try:
            with conn.cursor() as cursor:
                cursor.execute("""
                    SELECT * FROM predictions WHERE id = %s
                """, (prediction_id,))
                result = cursor.fetchone()
                
                if result:
                    result['predictions'] = json.loads(result['predictions'])
                    return result
                return None
        except Exception as e:
            print(f"Error getting prediction: {e}")
            return None
        finally:
            if conn:
                conn.close()
    
    def get_prediction_history(self, city=None, limit=10):
        if city and not SQLValidator.validate_city(city):
            raise ValidationError(f"Invalid city: {city}")
        
        if not SQLValidator.validate_limit(limit, min_val=1, max_val=1000):
            raise ValidationError(f"Invalid limit: {limit}")
        
        conn = self._get_connection()
        if conn is None:
            return []
        
        try:
            with conn.cursor() as cursor:
                if city:
                    cursor.execute("""
                        SELECT id, city, target, prediction_date, days, model_type, created_at
                        FROM predictions
                        WHERE city = %s
                        ORDER BY created_at DESC
                        LIMIT %s
                    """, (city, limit))
                else:
                    cursor.execute("""
                        SELECT id, city, target, prediction_date, days, model_type, created_at
                        FROM predictions
                        ORDER BY created_at DESC
                        LIMIT %s
                    """, (limit,))
                
                results = cursor.fetchall()
                return [dict(row) for row in results]
        except Exception as e:
            print(f"Error getting prediction history: {e}")
            return []
        finally:
            if conn:
                conn.close()
    
    def save_evaluation(self, prediction_id, city, target, metrics):
        if not SQLValidator.validate_uuid(prediction_id):
            raise ValidationError(f"Invalid prediction ID: {prediction_id}")
        
        if not SQLValidator.validate_city(city):
            raise ValidationError(f"Invalid city: {city}")
        
        if not SQLValidator.validate_target(target):
            raise ValidationError(f"Invalid target: {target}")
        
        conn = self._get_connection()
        if conn is None:
            return str(uuid.uuid4())
        
        try:
            evaluation_id = str(uuid.uuid4())
            
            with conn.cursor() as cursor:
                cursor.execute("""
                    INSERT INTO evaluations 
                    (id, prediction_id, city, target, mae, mse, rmse, r2_score, mape)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """, (
                    evaluation_id, prediction_id, city, target,
                    metrics.get('mae'), metrics.get('mse'), 
                    metrics.get('rmse'), metrics.get('r2'), metrics.get('mape')
                ))
            
            conn.commit()
            return evaluation_id
        except Exception as e:
            print(f"Error saving evaluation: {e}")
            return str(uuid.uuid4())
        finally:
            if conn:
                conn.close()
    
    def get_evaluation_trend(self, city, target, limit=30):
        if not SQLValidator.validate_city(city):
            raise ValidationError(f"Invalid city: {city}")
        
        if not SQLValidator.validate_target(target):
            raise ValidationError(f"Invalid target: {target}")
        
        if not SQLValidator.validate_limit(limit, min_val=1, max_val=1000):
            raise ValidationError(f"Invalid limit: {limit}")
        
        conn = self._get_connection()
        if conn is None:
            return []
        
        try:
            with conn.cursor() as cursor:
                cursor.execute("""
                    SELECT 
                        e.id,
                        e.prediction_id,
                        e.city,
                        e.target,
                        e.mae,
                        e.mse,
                        e.rmse,
                        e.r2_score,
                        e.mape,
                        e.evaluated_at,
                        p.prediction_date
                    FROM evaluations e
                    JOIN predictions p ON e.prediction_id = p.id
                    WHERE e.city = %s AND e.target = %s
                    ORDER BY e.evaluated_at DESC
                    LIMIT %s
                """, (city, target, limit))
                
                results = cursor.fetchall()
                return [dict(row) for row in results]
        except Exception as e:
            print(f"Error getting evaluation trend: {e}")
            return []
        finally:
            if conn:
                conn.close()
    
    def get_evaluation_summary(self, city=None, target=None):
        if city and not SQLValidator.validate_city(city):
            raise ValidationError(f"Invalid city: {city}")
        
        if target and not SQLValidator.validate_target(target):
            raise ValidationError(f"Invalid target: {target}")
        
        conn = self._get_connection()
        if conn is None:
            return {}
        
        try:
            conditions = []
            params = []
            
            if city:
                conditions.append("city = %s")
                params.append(city)
            if target:
                conditions.append("target = %s")
                params.append(target)
            
            where_clause = " AND ".join(conditions) if conditions else "1=1"
            
            query = f"""
                SELECT 
                    COUNT(*) as total_evaluations,
                    AVG(mae) as avg_mae,
                    AVG(mse) as avg_mse,
                    AVG(rmse) as avg_rmse,
                    AVG(r2_score) as avg_r2,
                    MIN(rmse) as min_rmse,
                    MAX(rmse) as max_rmse
                FROM evaluations
                WHERE {where_clause}
            """
            
            with conn.cursor() as cursor:
                cursor.execute(query, params)
                
                result = cursor.fetchone()
                return dict(result) if result else {}
        except Exception as e:
            print(f"Error getting evaluation summary: {e}")
            return {}
        finally:
            if conn:
                conn.close()
    
    def save_model_info(self, city, target, model_type, model_path, training_samples, mse, r2_score):
        if not SQLValidator.validate_city(city):
            raise ValidationError(f"Invalid city: {city}")
        
        if not SQLValidator.validate_target(target):
            raise ValidationError(f"Invalid target: {target}")
        
        if not SQLValidator.validate_model_type(model_type):
            raise ValidationError(f"Invalid model type: {model_type}")
        
        if training_samples is not None:
            if not SQLValidator.validate_limit(training_samples, min_val=1, max_val=10000000):
                raise ValidationError(f"Invalid training samples: {training_samples}")
        
        conn = self._get_connection()
        if conn is None:
            return str(uuid.uuid4())
        
        try:
            model_id = str(uuid.uuid4())
            
            with conn.cursor() as cursor:
                cursor.execute("""
                    INSERT INTO model_info 
                    (id, city, target, model_type, model_path, training_samples, mse, r2_score)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """, (model_id, city, target, model_type, model_path, training_samples, mse, r2_score))
            
            conn.commit()
            return model_id
        except Exception as e:
            print(f"Error saving model info: {e}")
            return str(uuid.uuid4())
        finally:
            if conn:
                conn.close()
            if conn:
                conn.close()
