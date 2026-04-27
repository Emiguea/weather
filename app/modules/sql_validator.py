import re
from typing import List, Optional, Any


class SQLValidator:
    ALLOWED_TABLES = {
        'weather_data',
        'weather_daily_stats', 
        'weather_monthly_stats'
    }
    
    ALLOWED_COLUMNS = {
        'date', 'time', 'city', 'temperature', 'humidity', 
        'pressure', 'wind_speed', 'wind_direction', 'precipitation',
        'cloud_cover', 'visibility', 'uv_index', 'year', 'month',
        'quarter', 'day_of_year', 'day_of_week'
    }
    
    ALLOWED_METRICS = {
        'temperature', 'precipitation', 'humidity', 'pressure'
    }
    
    ALLOWED_TARGETS = {
        'temperature', 'precipitation'
    }
    
    ALLOWED_MODEL_TYPES = {
        'random_forest', 'linear_regression', 'ridge', 'lasso', 'svr',
        'sarima', 'xgboost', 'lstm', 'stacking_ensemble'
    }
    
    TABLE_NAME_PATTERN = re.compile(r'^[a-zA-Z_][a-zA-Z0-9_]*$')
    COLUMN_NAME_PATTERN = re.compile(r'^[a-zA-Z_][a-zA-Z0-9_]*$')
    CITY_NAME_PATTERN = re.compile(r'^[\u4e00-\u9fa5a-zA-Z0-9_\s\-]{1,100}$')
    DATE_PATTERN = re.compile(r'^\d{4}-\d{2}-\d{2}$')
    UUID_PATTERN = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', re.IGNORECASE)
    HDFS_PATH_PATTERN = re.compile(r'^/[a-zA-Z0-9_/\-./]*$')
    
    @classmethod
    def validate_table_name(cls, table_name: str) -> bool:
        if not table_name:
            return False
        if table_name in cls.ALLOWED_TABLES:
            return True
        if cls.TABLE_NAME_PATTERN.match(table_name):
            if ';' in table_name or '--' in table_name or '/*' in table_name:
                return False
            if table_name.upper().startswith(('SELECT', 'INSERT', 'DELETE', 'UPDATE', 'DROP', 'CREATE', 'ALTER', 'UNION', 'JOIN')):
                return False
            return True
        return False
    
    @classmethod
    def validate_column_name(cls, column_name: str) -> bool:
        if not column_name:
            return False
        if column_name in cls.ALLOWED_COLUMNS:
            return True
        if cls.COLUMN_NAME_PATTERN.match(column_name):
            if ';' in column_name or '--' in column_name or '/*' in column_name:
                return False
            if column_name.upper().startswith(('SELECT', 'INSERT', 'DELETE', 'UPDATE', 'DROP', 'CREATE')):
                return False
            return True
        return False
    
    @classmethod
    def validate_metric(cls, metric: str) -> bool:
        return metric in cls.ALLOWED_METRICS
    
    @classmethod
    def validate_target(cls, target: str) -> bool:
        return target in cls.ALLOWED_TARGETS
    
    @classmethod
    def validate_model_type(cls, model_type: str) -> bool:
        return model_type in cls.ALLOWED_MODEL_TYPES
    
    @classmethod
    def validate_city(cls, city: str) -> bool:
        if not city:
            return False
        if len(city) > 100:
            return False
        if ';' in city or '--' in city or '/*' in city:
            return False
        if cls.CITY_NAME_PATTERN.match(city):
            return True
        return False
    
    @classmethod
    def validate_cities(cls, cities: List[str]) -> bool:
        if not cities:
            return False
        for city in cities:
            if not cls.validate_city(city):
                return False
        return True
    
    @classmethod
    def validate_date(cls, date_str: str) -> bool:
        if not date_str:
            return False
        if not cls.DATE_PATTERN.match(date_str):
            return False
        try:
            from datetime import datetime
            datetime.strptime(date_str, '%Y-%m-%d')
            return True
        except ValueError:
            return False
    
    @classmethod
    def validate_year(cls, year: Any) -> bool:
        try:
            year_int = int(year)
            return 1900 <= year_int <= 2100
        except (TypeError, ValueError):
            return False
    
    @classmethod
    def validate_limit(cls, limit: Any, min_val: int = 1, max_val: int = 1000) -> bool:
        try:
            limit_int = int(limit)
            return min_val <= limit_int <= max_val
        except (TypeError, ValueError):
            return False
    
    @classmethod
    def validate_days(cls, days: Any) -> bool:
        try:
            days_int = int(days)
            return 1 <= days_int <= 365
        except (TypeError, ValueError):
            return False
    
    @classmethod
    def validate_uuid(cls, uuid_str: str) -> bool:
        if not uuid_str:
            return False
        return bool(cls.UUID_PATTERN.match(uuid_str))
    
    @classmethod
    def validate_hdfs_path(cls, path: str) -> bool:
        if not path:
            return False
        if ';' in path or '--' in path or '/*' in path:
            return False
        if '\'' in path or '"' in path:
            return False
        return bool(cls.HDFS_PATH_PATTERN.match(path))
    
    @classmethod
    def sanitize_string(cls, value: str, max_length: int = 255) -> Optional[str]:
        if not value:
            return None
        value = str(value).strip()
        if len(value) > max_length:
            value = value[:max_length]
        value = value.replace(';', '').replace('--', '').replace('/*', '').replace('*/', '')
        value = value.replace('\'', '').replace('"', '')
        return value
    
    @classmethod
    def get_safe_table_name(cls, table_name: str) -> str:
        if not cls.validate_table_name(table_name):
            raise ValueError(f"Invalid table name: {table_name}")
        return table_name
    
    @classmethod
    def get_safe_column_name(cls, column_name: str) -> str:
        if not cls.validate_column_name(column_name):
            raise ValueError(f"Invalid column name: {column_name}")
        return column_name
    
    @classmethod
    def get_safe_metric(cls, metric: str) -> str:
        if not cls.validate_metric(metric):
            raise ValueError(f"Invalid metric: {metric}. Allowed: {cls.ALLOWED_METRICS}")
        return metric
    
    @classmethod
    def get_safe_target(cls, target: str) -> str:
        if not cls.validate_target(target):
            raise ValueError(f"Invalid target: {target}. Allowed: {cls.ALLOWED_TARGETS}")
        return target
    
    @classmethod
    def get_safe_model_type(cls, model_type: str) -> str:
        if not cls.validate_model_type(model_type):
            raise ValueError(f"Invalid model type: {model_type}. Allowed: {cls.ALLOWED_MODEL_TYPES}")
        return model_type


class ValidationError(Exception):
    pass


def validate_params(**validators):
    def decorator(func):
        def wrapper(*args, **kwargs):
            for param_name, validator in validators.items():
                value = kwargs.get(param_name)
                if value is not None:
                    if callable(validator):
                        if not validator(value):
                            raise ValidationError(f"Invalid parameter: {param_name}")
                    elif isinstance(validator, tuple):
                        validate_func, error_msg = validator
                        if not validate_func(value):
                            raise ValidationError(error_msg)
            return func(*args, **kwargs)
        return wrapper
    return decorator
