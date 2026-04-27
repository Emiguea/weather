CREATE DATABASE IF NOT EXISTS weather_db;

USE weather_db;

CREATE TABLE IF NOT EXISTS weather_data (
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
TBLPROPERTIES ('parquet.compression'='SNAPPY');

CREATE VIEW IF NOT EXISTS weather_daily_stats AS
SELECT
    date,
    city,
    AVG(temperature) as avg_temp,
    MIN(temperature) as min_temp,
    MAX(temperature) as max_temp,
    SUM(precipitation) as total_precipitation,
    AVG(humidity) as avg_humidity,
    AVG(pressure) as avg_pressure,
    AVG(wind_speed) as avg_wind_speed
FROM weather_data
GROUP BY date, city;

CREATE VIEW IF NOT EXISTS weather_monthly_stats AS
SELECT
    year,
    month,
    city,
    AVG(temperature) as avg_temp,
    MIN(temperature) as min_temp,
    MAX(temperature) as max_temp,
    SUM(precipitation) as total_precipitation,
    AVG(humidity) as avg_humidity
FROM weather_data
GROUP BY year, month, city;
