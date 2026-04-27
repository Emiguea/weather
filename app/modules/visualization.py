class VisualizationManager:
    def __init__(self):
        pass
    
    def prepare_temperature_chart(self, data):
        if not data:
            return {
                'labels': [],
                'datasets': []
            }
        
        cities = sorted(list(set(item['city'] for item in data)))
        dates = sorted(list(set(item['date'] for item in data)))
        
        city_data = {}
        for city in cities:
            city_data[city] = {'avg_temp': [], 'min_temp': [], 'max_temp': []}
        
        for date in dates:
            for city in cities:
                item = next((x for x in data if x['date'] == date and x['city'] == city), None)
                if item:
                    city_data[city]['avg_temp'].append(item.get('avg_temp'))
                    city_data[city]['min_temp'].append(item.get('min_temp'))
                    city_data[city]['max_temp'].append(item.get('max_temp'))
                else:
                    city_data[city]['avg_temp'].append(None)
                    city_data[city]['min_temp'].append(None)
                    city_data[city]['max_temp'].append(None)
        
        colors = [
            {'bg': 'rgba(54, 162, 235, 0.2)', 'border': 'rgb(54, 162, 235)'},
            {'bg': 'rgba(255, 99, 132, 0.2)', 'border': 'rgb(255, 99, 132)'},
            {'bg': 'rgba(75, 192, 192, 0.2)', 'border': 'rgb(75, 192, 192)'},
            {'bg': 'rgba(255, 159, 64, 0.2)', 'border': 'rgb(255, 159, 64)'},
        ]
        
        datasets = []
        for i, city in enumerate(cities):
            color = colors[i % len(colors)]
            datasets.append({
                'label': f'{city} - 平均温度',
                'data': city_data[city]['avg_temp'],
                'borderColor': color['border'],
                'backgroundColor': color['bg'],
                'fill': False,
                'tension': 0.4
            })
            datasets.append({
                'label': f'{city} - 最高温度',
                'data': city_data[city]['max_temp'],
                'borderColor': color['border'],
                'backgroundColor': 'transparent',
                'borderDash': [5, 5],
                'fill': False,
                'tension': 0.4
            })
            datasets.append({
                'label': f'{city} - 最低温度',
                'data': city_data[city]['min_temp'],
                'borderColor': color['border'],
                'backgroundColor': 'transparent',
                'borderDash': [2, 2],
                'fill': False,
                'tension': 0.4
            })
        
        return {
            'labels': dates,
            'datasets': datasets
        }
    
    def prepare_precipitation_chart(self, data):
        if not data:
            return {
                'labels': [],
                'datasets': []
            }
        
        cities = sorted(list(set(item['city'] for item in data)))
        dates = sorted(list(set(item['date'] for item in data)))
        
        city_data = {}
        for city in cities:
            city_data[city] = []
        
        for date in dates:
            for city in cities:
                item = next((x for x in data if x['date'] == date and x['city'] == city), None)
                if item:
                    city_data[city].append(item.get('total_precipitation', 0))
                else:
                    city_data[city].append(0)
        
        colors = [
            'rgba(54, 162, 235, 0.8)',
            'rgba(255, 99, 132, 0.8)',
            'rgba(75, 192, 192, 0.8)',
            'rgba(255, 159, 64, 0.8)',
        ]
        
        datasets = []
        for i, city in enumerate(cities):
            datasets.append({
                'label': f'{city} - 降水量',
                'data': city_data[city],
                'backgroundColor': colors[i % len(colors)],
                'borderColor': colors[i % len(colors)].replace('0.8', '1'),
                'borderWidth': 1
            })
        
        return {
            'labels': dates,
            'datasets': datasets
        }
    
    def prepare_monthly_chart(self, data):
        if not data:
            return {
                'labels': [],
                'datasets': []
            }
        
        months = [item['month'] for item in data]
        month_names = ['1月', '2月', '3月', '4月', '5月', '6月', '7月', '8月', '9月', '10月', '11月', '12月']
        labels = [month_names[m - 1] if 1 <= m <= 12 else str(m) for m in months]
        
        avg_temp = [item['avg_temperature'] for item in data]
        avg_precip = [item['avg_precipitation'] for item in data]
        avg_humidity = [item['avg_humidity'] for item in data]
        
        datasets = [
            {
                'label': '平均温度 (°C)',
                'data': avg_temp,
                'borderColor': 'rgb(255, 99, 132)',
                'backgroundColor': 'rgba(255, 99, 132, 0.2)',
                'yAxisID': 'y'
            },
            {
                'label': '平均降水量 (mm)',
                'data': avg_precip,
                'borderColor': 'rgb(54, 162, 235)',
                'backgroundColor': 'rgba(54, 162, 235, 0.2)',
                'yAxisID': 'y1'
            },
            {
                'label': '平均湿度 (%)',
                'data': avg_humidity,
                'borderColor': 'rgb(75, 192, 192)',
                'backgroundColor': 'rgba(75, 192, 192, 0.2)',
                'yAxisID': 'y2'
            }
        ]
        
        return {
            'labels': labels,
            'datasets': datasets
        }
    
    def prepare_comparison_chart(self, data, metric='temperature'):
        if not data:
            return {
                'labels': [],
                'datasets': []
            }
        
        cities = sorted(list(set(item['city'] for item in data)))
        dates = sorted(list(set(item['date'] for item in data)))
        
        city_data = {}
        for city in cities:
            city_data[city] = []
        
        for date in dates:
            for city in cities:
                item = next((x for x in data if x['date'] == date and x['city'] == city), None)
                if item:
                    city_data[city].append(item.get('value'))
                else:
                    city_data[city].append(None)
        
        metric_labels = {
            'temperature': '温度 (°C)',
            'precipitation': '降水量 (mm)',
            'humidity': '湿度 (%)',
            'pressure': '气压 (hPa)'
        }
        metric_label = metric_labels.get(metric, metric)
        
        colors = [
            {'bg': 'rgba(54, 162, 235, 0.2)', 'border': 'rgb(54, 162, 235)'},
            {'bg': 'rgba(255, 99, 132, 0.2)', 'border': 'rgb(255, 99, 132)'},
            {'bg': 'rgba(75, 192, 192, 0.2)', 'border': 'rgb(75, 192, 192)'},
            {'bg': 'rgba(255, 159, 64, 0.2)', 'border': 'rgb(255, 159, 64)'},
        ]
        
        datasets = []
        for i, city in enumerate(cities):
            color = colors[i % len(colors)]
            datasets.append({
                'label': f'{city} - {metric_label}',
                'data': city_data[city],
                'borderColor': color['border'],
                'backgroundColor': color['bg'],
                'fill': False,
                'tension': 0.4
            })
        
        return {
            'labels': dates,
            'datasets': datasets,
            'metric_label': metric_label
        }
    
    def prepare_heatmap(self, data):
        if not data:
            return {
                'cities': [],
                'months': [],
                'values': []
            }
        
        cities = sorted(list(set(item['city'] for item in data)))
        months = sorted(list(set(item['month'] for item in data)))
        
        month_names = ['1月', '2月', '3月', '4月', '5月', '6月', '7月', '8月', '9月', '10月', '11月', '12月']
        month_labels = [month_names[m - 1] if 1 <= m <= 12 else str(m) for m in months]
        
        values = []
        for city in cities:
            row = []
            for month in months:
                item = next((x for x in data if x['city'] == city and x['month'] == month), None)
                row.append(item.get('value') if item else None)
            values.append(row)
        
        return {
            'cities': cities,
            'months': month_labels,
            'values': values
        }
    
    def prepare_prediction_chart(self, historical_data, predictions, target='temperature'):
        if not historical_data and not predictions:
            return {
                'labels': [],
                'datasets': []
            }
        
        historical_labels = []
        historical_values = []
        for item in historical_data[-30:] if historical_data else []:
            historical_labels.append(item.get('date', ''))
            historical_values.append(item.get('avg_temp' if target == 'temperature' else 'total_precipitation'))
        
        prediction_labels = []
        prediction_values = []
        for item in predictions:
            prediction_labels.append(item.get('date', ''))
            prediction_values.append(item.get('prediction'))
        
        all_labels = historical_labels + prediction_labels
        
        datasets = []
        
        if historical_values:
            datasets.append({
                'label': f'历史{ "温度" if target == "temperature" else "降水量" }',
                'data': historical_values + [None] * len(prediction_values),
                'borderColor': 'rgb(54, 162, 235)',
                'backgroundColor': 'rgba(54, 162, 235, 0.1)',
                'fill': True,
                'tension': 0.4
            })
        
        if prediction_values:
            datasets.append({
                'label': f'预测{ "温度" if target == "temperature" else "降水量" }',
                'data': [None] * len(historical_values) + prediction_values,
                'borderColor': 'rgb(255, 99, 132)',
                'backgroundColor': 'rgba(255, 99, 132, 0.1)',
                'borderDash': [5, 5],
                'fill': True,
                'tension': 0.4
            })
        
        return {
            'labels': all_labels,
            'datasets': datasets
        }
