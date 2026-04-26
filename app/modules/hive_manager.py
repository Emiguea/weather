import pandas as pd
from datetime import datetime, timedelta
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
            print(f"Warning: Hive connection not available. Query: {query}")
            return []
    
    def create_weather_table(self, table_name='weather_data'):
        query = f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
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
        query = f"""
        LOAD DATA INPATH '{hdfs_path}' 
        INTO TABLE {table_name}
        """
        self.execute_query(query)
        return True
    
    def list_tables(self):
        query = "SHOW TABLES"
        result = self.execute_query(query)
        return [row[0] for row in result] if result else []
    
    def preview_table(self, table_name, limit=10):
        query = f"SELECT * FROM {table_name} LIMIT {limit}"
        result = self.execute_query(query)
        
        cursor = self._get_cursor()
        columns = []
        if cursor and cursor.description:
            columns = [desc[0] for desc in cursor.description]
        
        if result and columns:
            return [dict(zip(columns, row)) for row in result]
        return []
    
    def get_table_statistics(self, table_name):
        query = f"""
        SELECT 
            COUNT(*) as total_records,
            MIN(temperature) as min_temp,
            MAX(temperature) as max_temp,
            AVG(temperature) as avg_temp,
            MIN(precipitation) as min_precip,
            MAX(precipitation) as max_precip,
            AVG(precipitation) as avg_precip
        FROM {table_name}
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
        conditions = []
        if start_date:
            conditions.append(f"date >= '{start_date}'")
        if end_date:
            conditions.append(f"date <= '{end_date}'")
        if city:
            conditions.append(f"city = '{city}'")
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        
        query = f"""
        SELECT 
            date,
            city,
            AVG(temperature) as avg_temp,
            MIN(temperature) as min_temp,
            MAX(temperature) as max_temp
        FROM {table_name}
        WHERE {where_clause}
        GROUP BY date, city
        ORDER BY date
        """
        result = self.execute_query(query)
        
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
        conditions = []
        if start_date:
            conditions.append(f"date >= '{start_date}'")
        if end_date:
            conditions.append(f"date <= '{end_date}'")
        if city:
            conditions.append(f"city = '{city}'")
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        
        query = f"""
        SELECT 
            date,
            city,
            SUM(precipitation) as total_precip,
            AVG(precipitation) as avg_precip
        FROM {table_name}
        WHERE {where_clause}
        GROUP BY date, city
        ORDER BY date
        """
        result = self.execute_query(query)
        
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
        conditions = []
        if year:
            conditions.append(f"year = {year}")
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        
        query = f"""
        SELECT 
            month,
            AVG(temperature) as avg_temp,
            AVG(precipitation) as avg_precip,
            AVG(humidity) as avg_humidity
        FROM {table_name}
        WHERE {where_clause}
        GROUP BY month
        ORDER BY month
        """
        result = self.execute_query(query)
        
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
        
        cities_str = "','".join(cities)
        metric_col = metric if metric in ['temperature', 'precipitation', 'humidity', 'pressure'] else 'temperature'
        
        query = f"""
        SELECT 
            date,
            city,
            AVG({metric_col}) as value
        FROM {table_name}
        WHERE city IN ('{cities_str}')
        GROUP BY date, city
        ORDER BY date, city
        """
        result = self.execute_query(query)
        
        return [
            {
                'date': str(row[0]),
                'city': row[1],
                'value': row[2]
            }
            for row in result
        ] if result else []
    
    def get_heatmap_data(self, table_name, metric='temperature'):
        metric_col = metric if metric in ['temperature', 'precipitation', 'humidity'] else 'temperature'
        
        query = f"""
        SELECT 
            city,
            month,
            AVG({metric_col}) as value
        FROM {table_name}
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
        conditions = []
        if city:
            conditions.append(f"city = '{city}'")
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        
        query = f"""
        SELECT 
            date,
            temperature,
            humidity,
            pressure,
            wind_speed,
            precipitation
        FROM {table_name}
        WHERE {where_clause}
        ORDER BY date
        """
        result = self.execute_query(query)
        
        return pd.DataFrame(
            result,
            columns=['date', 'temperature', 'humidity', 'pressure', 'wind_speed', 'precipitation']
        ) if result else pd.DataFrame()
    
    def get_actual_data(self, city, start_date, target='temperature'):
        end_date = (datetime.strptime(start_date, '%Y-%m-%d') + timedelta(days=7)).strftime('%Y-%m-%d')
        
        query = f"""
        SELECT 
            date,
            {target}
        FROM weather_data
        WHERE city = '{city}' 
        AND date >= '{start_date}' 
        AND date < '{end_date}'
        ORDER BY date
        """
        result = self.execute_query(query)
        
        return [row[1] for row in result] if result else []
