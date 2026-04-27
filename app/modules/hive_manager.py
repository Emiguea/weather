import pandas as pd
from datetime import datetime, timedelta
from app.modules.sql_validator import SQLValidator, ValidationError

try:
    from pyhive import hive
except ImportError:
    hive = None


class HiveManager:
    def __init__(self, config):
        self.config = config
        self.host = config.get('HIVE_HOST', 'localhost')
        self.port = config.get('HIVE_PORT', 10000)
        self.database = config.get('HIVE_DATABASE', 'weather_db')
        self.connection = None
        
        if hive:
            try:
                self.connection = hive.Connection(
                    host=self.host,
                    port=self.port,
                    database=self.database
                )
            except Exception as e:
                print(f"Warning: Could not connect to Hive: {e}")
    
    def _get_cursor(self):
        if self.connection:
            return self.connection.cursor()
        return None
    
    def execute_query(self, query, params=None):
        cursor = self._get_cursor()
        if cursor:
            try:
                if params:
                    cursor.execute(query, params)
                else:
                    cursor.execute(query)
                return cursor.fetchall()
            except Exception as e:
                raise Exception(f"Query execution failed: {e}")
        else:
            print(f"Warning: Hive connection not available.")
            return []
    
    def create_weather_table(self, table_name='weather_data'):
        safe_table = SQLValidator.get_safe_table_name(table_name)
        
        query = f"""
        CREATE TABLE IF NOT EXISTS {safe_table} (
            date DATE,
            time STRING,
            city STRING,
            temperature DOUBLE,
            humidity DOUBLE,
            pressure DOUBLE,
            wind_speed DOUBLE,
            wind_direction STRING,
            precipitation DOUBLE,
            cloud_cover DOUBLE,
            visibility DOUBLE,
            uv_index INT
        )
        PARTITIONED BY (year INT, month INT)
        STORED AS PARQUET
        """
        self.execute_query(query)
        return True
    
    def load_data(self, hdfs_path, table_name='weather_data'):
        if not SQLValidator.validate_hdfs_path(hdfs_path):
            raise ValidationError(f"Invalid HDFS path: {hdfs_path}")
        
        safe_table = SQLValidator.get_safe_table_name(table_name)
        
        query = f"""
        LOAD DATA INPATH ?
        INTO TABLE {safe_table}
        """
        self.execute_query(query, (hdfs_path,))
        return True
    
    def list_tables(self):
        query = "SHOW TABLES"
        result = self.execute_query(query)
        return [row[0] for row in result] if result else []
    
    def preview_table(self, table_name, limit=10):
        safe_table = SQLValidator.get_safe_table_name(table_name)
        
        if not SQLValidator.validate_limit(limit, min_val=1, max_val=1000):
            raise ValidationError(f"Invalid limit: {limit}. Must be between 1 and 1000")
        
        query = f"SELECT * FROM {safe_table} LIMIT ?"
        result = self.execute_query(query, (limit,))
        
        cursor = self._get_cursor()
        columns = []
        if cursor and cursor.description:
            columns = [desc[0] for desc in cursor.description]
        
        if result and columns:
            return [dict(zip(columns, row)) for row in result]
        return []
    
    def get_table_statistics(self, table_name):
        safe_table = SQLValidator.get_safe_table_name(table_name)
        
        query = f"""
        SELECT 
            COUNT(*) as total_records,
            MIN(temperature) as min_temp,
            MAX(temperature) as max_temp,
            AVG(temperature) as avg_temp,
            MIN(precipitation) as min_precip,
            MAX(precipitation) as max_precip,
            AVG(precipitation) as avg_precip
        FROM {safe_table}
        """
        result = self.execute_query(query)
        
        if result:
            row = result[0]
            return {
                'total_records': row[0],
                'min_temperature': row[1],
                'max_temperature': row[2],
                'avg_temperature': row[3],
                'min_precipitation': row[4],
                'max_precipitation': row[5],
                'avg_precipitation': row[6]
            }
        return {}
    
    def get_temperature_trend(self, table_name, start_date=None, end_date=None, city=None):
        safe_table = SQLValidator.get_safe_table_name(table_name)
        
        conditions = []
        params = []
        
        if start_date:
            if not SQLValidator.validate_date(start_date):
                raise ValidationError(f"Invalid start date: {start_date}")
            conditions.append("date >= ?")
            params.append(start_date)
        
        if end_date:
            if not SQLValidator.validate_date(end_date):
                raise ValidationError(f"Invalid end date: {end_date}")
            conditions.append("date <= ?")
            params.append(end_date)
        
        if city:
            if not SQLValidator.validate_city(city):
                raise ValidationError(f"Invalid city: {city}")
            conditions.append("city = ?")
            params.append(city)
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        
        query = f"""
        SELECT 
            date,
            city,
            AVG(temperature) as avg_temp,
            MIN(temperature) as min_temp,
            MAX(temperature) as max_temp
        FROM {safe_table}
        WHERE {where_clause}
        GROUP BY date, city
        ORDER BY date
        """
        result = self.execute_query(query, params)
        
        return [
            {
                'date': str(row[0]),
                'city': row[1],
                'avg_temp': row[2],
                'min_temp': row[3],
                'max_temp': row[4]
            }
            for row in result
        ] if result else []
    
    def get_precipitation_trend(self, table_name, start_date=None, end_date=None, city=None):
        safe_table = SQLValidator.get_safe_table_name(table_name)
        
        conditions = []
        params = []
        
        if start_date:
            if not SQLValidator.validate_date(start_date):
                raise ValidationError(f"Invalid start date: {start_date}")
            conditions.append("date >= ?")
            params.append(start_date)
        
        if end_date:
            if not SQLValidator.validate_date(end_date):
                raise ValidationError(f"Invalid end date: {end_date}")
            conditions.append("date <= ?")
            params.append(end_date)
        
        if city:
            if not SQLValidator.validate_city(city):
                raise ValidationError(f"Invalid city: {city}")
            conditions.append("city = ?")
            params.append(city)
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        
        query = f"""
        SELECT 
            date,
            city,
            SUM(precipitation) as total_precip,
            AVG(precipitation) as avg_precip
        FROM {safe_table}
        WHERE {where_clause}
        GROUP BY date, city
        ORDER BY date
        """
        result = self.execute_query(query, params)
        
        return [
            {
                'date': str(row[0]),
                'city': row[1],
                'total_precipitation': row[2],
                'avg_precipitation': row[3]
            }
            for row in result
        ] if result else []
    
    def get_monthly_average(self, table_name, year=None):
        safe_table = SQLValidator.get_safe_table_name(table_name)
        
        conditions = []
        params = []
        
        if year:
            if not SQLValidator.validate_year(year):
                raise ValidationError(f"Invalid year: {year}")
            conditions.append("year = ?")
            params.append(int(year))
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        
        query = f"""
        SELECT 
            month,
            AVG(temperature) as avg_temp,
            AVG(precipitation) as avg_precip,
            AVG(humidity) as avg_humidity
        FROM {safe_table}
        WHERE {where_clause}
        GROUP BY month
        ORDER BY month
        """
        result = self.execute_query(query, params)
        
        return [
            {
                'month': row[0],
                'avg_temperature': row[1],
                'avg_precipitation': row[2],
                'avg_humidity': row[3]
            }
            for row in result
        ] if result else []
    
    def get_city_comparison(self, table_name, cities, metric='temperature'):
        if not cities:
            return []
        
        safe_table = SQLValidator.get_safe_table_name(table_name)
        safe_metric = SQLValidator.get_safe_metric(metric)
        
        if not SQLValidator.validate_cities(cities):
            raise ValidationError(f"Invalid cities: {cities}")
        
        placeholders = ', '.join(['?' for _ in cities])
        
        query = f"""
        SELECT 
            date,
            city,
            AVG({safe_metric}) as value
        FROM {safe_table}
        WHERE city IN ({placeholders})
        GROUP BY date, city
        ORDER BY date, city
        """
        result = self.execute_query(query, cities)
        
        return [
            {
                'date': str(row[0]),
                'city': row[1],
                'value': row[2]
            }
            for row in result
        ] if result else []
    
    def get_heatmap_data(self, table_name, metric='temperature'):
        safe_table = SQLValidator.get_safe_table_name(table_name)
        safe_metric = SQLValidator.get_safe_metric(metric)
        
        query = f"""
        SELECT 
            city,
            month,
            AVG({safe_metric}) as value
        FROM {safe_table}
        GROUP BY city, month
        ORDER BY city, month
        """
        result = self.execute_query(query)
        
        return [
            {
                'city': row[0],
                'month': row[1],
                'value': row[2]
            }
            for row in result
        ] if result else []
    
    def get_training_data(self, table_name, city=None, target='temperature'):
        safe_table = SQLValidator.get_safe_table_name(table_name)
        safe_target = SQLValidator.get_safe_target(target)
        
        conditions = []
        params = []
        
        if city:
            if not SQLValidator.validate_city(city):
                raise ValidationError(f"Invalid city: {city}")
            conditions.append("city = ?")
            params.append(city)
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        
        query = f"""
        SELECT 
            date,
            temperature,
            humidity,
            pressure,
            wind_speed,
            precipitation
        FROM {safe_table}
        WHERE {where_clause}
        ORDER BY date
        """
        result = self.execute_query(query, params)
        
        return pd.DataFrame(
            result,
            columns=['date', 'temperature', 'humidity', 'pressure', 'wind_speed', 'precipitation']
        ) if result else pd.DataFrame()
    
    def get_actual_data(self, city, start_date, target='temperature'):
        if not SQLValidator.validate_city(city):
            raise ValidationError(f"Invalid city: {city}")
        
        if not SQLValidator.validate_date(start_date):
            raise ValidationError(f"Invalid start date: {start_date}")
        
        safe_target = SQLValidator.get_safe_target(target)
        
        end_date = (datetime.strptime(start_date, '%Y-%m-%d') + timedelta(days=7)).strftime('%Y-%m-%d')
        
        query = f"""
        SELECT 
            date,
            {safe_target}
        FROM weather_data
        WHERE city = ? 
        AND date >= ? 
        AND date < ?
        ORDER BY date
        """
        result = self.execute_query(query, (city, start_date, end_date))
        
        return [row[1] for row in result] if result else []
