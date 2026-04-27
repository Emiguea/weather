import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_sample_data(start_date='2023-01-01', days=365, cities=None, output_file='data/sample_weather_data.csv'):
    if cities is None:
        cities = ['北京', '上海', '广州', '深圳', '杭州', '成都', '武汉', '西安']
    
    start = datetime.strptime(start_date, '%Y-%m-%d')
    dates = [start + timedelta(days=i) for i in range(days)]
    
    data = []
    
    city_climate = {
        '北京': {'temp_base': 12, 'temp_seasonal': 15, 'precip_base': 2, 'humidity_base': 50},
        '上海': {'temp_base': 17, 'temp_seasonal': 12, 'precip_base': 4, 'humidity_base': 65},
        '广州': {'temp_base': 23, 'temp_seasonal': 8, 'precip_base': 5, 'humidity_base': 75},
        '深圳': {'temp_base': 24, 'temp_seasonal': 7, 'precip_base': 5, 'humidity_base': 72},
        '杭州': {'temp_base': 17, 'temp_seasonal': 13, 'precip_base': 4, 'humidity_base': 68},
        '成都': {'temp_base': 16, 'temp_seasonal': 10, 'precip_base': 3, 'humidity_base': 70},
        '武汉': {'temp_base': 17, 'temp_seasonal': 14, 'precip_base': 4, 'humidity_base': 65},
        '西安': {'temp_base': 14, 'temp_seasonal': 14, 'precip_base': 1, 'humidity_base': 55}
    }
    
    for date in dates:
        day_of_year = date.timetuple().tm_yday
        
        for city in cities:
            climate = city_climate.get(city, city_climate['北京'])
            
            seasonal_factor = np.sin((day_of_year - 80) * 2 * np.pi / 365)
            
            temp = climate['temp_base'] + climate['temp_seasonal'] * seasonal_factor
            temp += np.random.normal(0, 2)
            
            humidity = climate['humidity_base'] + np.random.normal(0, 10)
            humidity = max(20, min(100, humidity))
            
            pressure = 1013 + np.random.normal(0, 5)
            
            wind_speed = 5 + np.random.normal(0, 3)
            wind_speed = max(0, wind_speed)
            
            wind_directions = ['北', '东北', '东', '东南', '南', '西南', '西', '西北']
            wind_direction = random.choice(wind_directions)
            
            precip_base = climate['precip_base']
            if seasonal_factor > 0.3:
                precip_base *= 1.5
            
            precipitation = max(0, np.random.exponential(precip_base))
            if random.random() < 0.7:
                precipitation = 0
            
            cloud_cover = 50 + np.random.normal(0, 30)
            cloud_cover = max(0, min(100, cloud_cover))
            
            visibility = 10 + np.random.normal(0, 3)
            visibility = max(1, min(20, visibility))
            
            uv_index = int(5 + 3 * seasonal_factor + np.random.normal(0, 1))
            uv_index = max(0, min(11, uv_index))
            
            data.append({
                'date': date.strftime('%Y-%m-%d'),
                'time': '12:00:00',
                'city': city,
                'temperature': round(temp, 1),
                'humidity': round(humidity, 1),
                'pressure': round(pressure, 1),
                'wind_speed': round(wind_speed, 1),
                'wind_direction': wind_direction,
                'precipitation': round(precipitation, 2),
                'cloud_cover': round(cloud_cover, 1),
                'visibility': round(visibility, 1),
                'uv_index': uv_index,
                'year': date.year,
                'month': date.month
            })
    
    df = pd.DataFrame(data)
    
    import os
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    print(f"Sample data generated: {output_file}")
    print(f"Total records: {len(df)}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Cities: {df['city'].unique().tolist()}")
    
    return df

if __name__ == '__main__':
    generate_sample_data(
        start_date='2023-01-01',
        days=365,
        output_file='data/sample_weather_data.csv'
    )
