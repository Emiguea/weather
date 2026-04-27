import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class EvaluationManager:
    def __init__(self):
        pass
    
    def calculate_metrics(self, actual, predicted):
        if not actual or not predicted:
            return {
                'mae': None,
                'mse': None,
                'rmse': None,
                'r2': None,
                'mape': None
            }
        
        actual = np.array([x for x in actual if x is not None], dtype=np.float64)
        predicted = np.array([x for x in predicted if x is not None], dtype=np.float64)
        
        if len(actual) == 0 or len(predicted) == 0:
            return {
                'mae': None,
                'mse': None,
                'rmse': None,
                'r2': None,
                'mape': None
            }
        
        min_len = min(len(actual), len(predicted))
        actual = actual[:min_len]
        predicted = predicted[:min_len]
        
        mae = mean_absolute_error(actual, predicted)
        mse = mean_squared_error(actual, predicted)
        rmse = np.sqrt(mse)
        
        if len(actual) > 1:
            r2 = r2_score(actual, predicted)
        else:
            r2 = None
        
        mape = self._calculate_mape(actual, predicted)
        
        return {
            'mae': round(float(mae), 4),
            'mse': round(float(mse), 4),
            'rmse': round(float(rmse), 4),
            'r2': round(float(r2), 4) if r2 is not None else None,
            'mape': round(float(mape), 4) if mape is not None else None
        }
    
    def _calculate_mape(self, actual, predicted):
        actual = np.array(actual, dtype=np.float64)
        predicted = np.array(predicted, dtype=np.float64)
        
        mask = actual != 0
        if np.sum(mask) == 0:
            return None
        
        actual_non_zero = actual[mask]
        predicted_non_zero = predicted[mask]
        
        mape = np.mean(np.abs((actual_non_zero - predicted_non_zero) / actual_non_zero)) * 100
        return mape
    
    def calculate_confidence_interval(self, predictions, confidence=0.95):
        if not predictions:
            return None
        
        values = [p.get('prediction') for p in predictions if p.get('prediction') is not None]
        if not values:
            return None
        
        values = np.array(values, dtype=np.float64)
        mean = np.mean(values)
        std = np.std(values)
        n = len(values)
        
        from scipy import stats
        margin = stats.t.ppf((1 + confidence) / 2, n - 1) * (std / np.sqrt(n))
        
        return {
            'mean': round(float(mean), 4),
            'std': round(float(std), 4),
            'lower_bound': round(float(mean - margin), 4),
            'upper_bound': round(float(mean + margin), 4),
            'confidence': confidence
        }
    
    def evaluate_model_performance(self, y_true, y_pred, model_name='Model'):
        metrics = self.calculate_metrics(y_true, y_pred)
        
        performance = {
            'model_name': model_name,
            'metrics': metrics,
            'interpretation': self._interpret_metrics(metrics)
        }
        
        return performance
    
    def _interpret_metrics(self, metrics):
        interpretation = {}
        
        if metrics.get('rmse') is not None:
            rmse = metrics['rmse']
            if rmse < 1:
                interpretation['rmse'] = '优秀：预测误差非常小'
            elif rmse < 3:
                interpretation['rmse'] = '良好：预测误差较小'
            elif rmse < 5:
                interpretation['rmse'] = '一般：预测误差中等'
            else:
                interpretation['rmse'] = '需改进：预测误差较大'
        
        if metrics.get('r2') is not None:
            r2 = metrics['r2']
            if r2 > 0.9:
                interpretation['r2'] = '优秀：模型拟合度非常好'
            elif r2 > 0.7:
                interpretation['r2'] = '良好：模型拟合度较好'
            elif r2 > 0.5:
                interpretation['r2'] = '一般：模型拟合度中等'
            else:
                interpretation['r2'] = '需改进：模型拟合度较差'
        
        if metrics.get('mape') is not None:
            mape = metrics['mape']
            if mape < 5:
                interpretation['mape'] = '优秀：平均百分比误差非常小'
            elif mape < 10:
                interpretation['mape'] = '良好：平均百分比误差较小'
            elif mape < 20:
                interpretation['mape'] = '一般：平均百分比误差中等'
            else:
                interpretation['mape'] = '需改进：平均百分比误差较大'
        
        return interpretation
    
    def compare_models(self, model_results):
        if not model_results:
            return []
        
        comparison = []
        for result in model_results:
            model_name = result.get('model_name', 'Unknown')
            metrics = result.get('metrics', {})
            
            comparison.append({
                'model_name': model_name,
                'rmse': metrics.get('rmse'),
                'r2': metrics.get('r2'),
                'mae': metrics.get('mae'),
                'mape': metrics.get('mape')
            })
        
        comparison_sorted = sorted(
            comparison,
            key=lambda x: (x['rmse'] if x['rmse'] is not None else float('inf'))
        )
        
        return comparison_sorted
    
    def calculate_error_distribution(self, actual, predicted):
        if not actual or not predicted:
            return {}
        
        actual = np.array([x for x in actual if x is not None], dtype=np.float64)
        predicted = np.array([x for x in predicted if x is not None], dtype=np.float64)
        
        min_len = min(len(actual), len(predicted))
        actual = actual[:min_len]
        predicted = predicted[:min_len]
        
        errors = actual - predicted
        
        distribution = {
            'mean_error': round(float(np.mean(errors)), 4),
            'median_error': round(float(np.median(errors)), 4),
            'std_error': round(float(np.std(errors)), 4),
            'min_error': round(float(np.min(errors)), 4),
            'max_error': round(float(np.max(errors)), 4),
            'error_range': round(float(np.max(errors) - np.min(errors)), 4)
        }
        
        return distribution
