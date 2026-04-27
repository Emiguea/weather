document.addEventListener('DOMContentLoaded', function() {
    initNavigation();
    initEventListeners();
});

function initNavigation() {
    const navLinks = document.querySelectorAll('.nav-link');
    const sections = document.querySelectorAll('.section');

    navLinks.forEach(link => {
        link.addEventListener('click', function(e) {
            e.preventDefault();
            
            navLinks.forEach(l => l.classList.remove('active'));
            this.classList.add('active');
            
            const sectionId = this.dataset.section + '-section';
            sections.forEach(section => {
                section.classList.remove('active');
                if (section.id === sectionId) {
                    section.classList.add('active');
                }
            });
        });
    });
}

function initEventListeners() {
    document.getElementById('upload-form').addEventListener('submit', handleUpload);
    document.getElementById('refresh-tables').addEventListener('click', loadTables);
    document.getElementById('preview-data').addEventListener('click', previewData);
    document.getElementById('get-stats').addEventListener('click', getStatistics);
    
    document.getElementById('show-temp-chart').addEventListener('click', showTemperatureChart);
    document.getElementById('show-precip-chart').addEventListener('click', showPrecipitationChart);
    document.getElementById('show-monthly-chart').addEventListener('click', showMonthlyChart);
    document.getElementById('show-compare-chart').addEventListener('click', showComparisonChart);
    
    document.getElementById('train-model-btn').addEventListener('click', trainModel);
    document.getElementById('refresh-models').addEventListener('click', loadModels);
    document.getElementById('predict-btn').addEventListener('click', makePrediction);
    document.getElementById('show-history').addEventListener('click', loadPredictionHistory);
    
    document.getElementById('evaluate-btn').addEventListener('click', evaluatePrediction);
    document.getElementById('show-trend').addEventListener('click', showEvaluationTrend);
    document.getElementById('show-summary').addEventListener('click', showEvaluationSummary);
}

async function handleUpload(e) {
    e.preventDefault();
    
    const formData = new FormData();
    const fileInput = document.getElementById('data-file');
    const tableName = document.getElementById('table-name').value;
    
    formData.append('file', fileInput.files[0]);
    formData.append('table_name', tableName);
    
    const resultDiv = document.getElementById('upload-result');
    resultDiv.innerHTML = '<p>正在上传数据...</p>';
    
    try {
        const response = await fetch('/data/import', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.success) {
            resultDiv.innerHTML = `
                <p class="success">✅ 数据导入成功！</p>
                <p>文件名: ${data.filename}</p>
                <p>HDFS路径: ${data.hdfs_path}</p>
                <p>表名: ${data.table_name}</p>
            `;
            loadTables();
        } else {
            resultDiv.innerHTML = `<p class="error">❌ 导入失败: ${data.error}</p>`;
        }
    } catch (error) {
        resultDiv.innerHTML = `<p class="error">❌ 请求失败: ${error.message}</p>`;
    }
}

async function loadTables() {
    const resultDiv = document.getElementById('tables-list');
    resultDiv.innerHTML = '<p>正在加载表列表...</p>';
    
    try {
        const response = await fetch('/data/list');
        const data = await response.json();
        
        if (data.success && data.tables.length > 0) {
            const tableOptions = data.tables.map(t => `<option value="${t}">${t}</option>`).join('');
            
            resultDiv.innerHTML = `
                <p>找到 ${data.tables.length} 个表:</p>
                <ul>${data.tables.map(t => `<li>📋 ${t}</li>`).join('')}</ul>
            `;
            
            document.getElementById('preview-table').innerHTML = tableOptions;
            document.getElementById('stats-table').innerHTML = tableOptions;
            document.getElementById('temp-table').innerHTML = tableOptions;
            document.getElementById('precip-table').innerHTML = tableOptions;
            document.getElementById('monthly-table').innerHTML = tableOptions;
            document.getElementById('compare-table').innerHTML = tableOptions;
            document.getElementById('train-table').innerHTML = tableOptions;
        } else {
            resultDiv.innerHTML = '<p>没有找到数据表</p>';
        }
    } catch (error) {
        resultDiv.innerHTML = `<p class="error">❌ 加载失败: ${error.message}</p>`;
    }
}

async function previewData() {
    const tableName = document.getElementById('preview-table').value;
    const limit = document.getElementById('preview-limit').value;
    const resultDiv = document.getElementById('preview-result');
    
    resultDiv.innerHTML = '<p>正在加载数据...</p>';
    
    try {
        const response = await fetch(`/data/preview/${tableName}?limit=${limit}`);
        const data = await response.json();
        
        if (data.success && data.data.length > 0) {
            const columns = Object.keys(data.data[0]);
            const headerRow = columns.map(c => `<th>${c}</th>`).join('');
            const dataRows = data.data.map(row => 
                `<tr>${columns.map(c => `<td>${row[c]}</td>`).join('')}</tr>`
            ).join('');
            
            resultDiv.innerHTML = `
                <table>
                    <thead><tr>${headerRow}</tr></thead>
                    <tbody>${dataRows}</tbody>
                </table>
            `;
        } else {
            resultDiv.innerHTML = '<p>没有数据</p>';
        }
    } catch (error) {
        resultDiv.innerHTML = `<p class="error">❌ 加载失败: ${error.message}</p>`;
    }
}

async function getStatistics() {
    const tableName = document.getElementById('stats-table').value;
    const resultDiv = document.getElementById('stats-result');
    
    resultDiv.innerHTML = '<p>正在加载统计数据...</p>';
    
    try {
        const response = await fetch(`/data/stats/${tableName}`);
        const data = await response.json();
        
        if (data.success && data.statistics) {
            const stats = data.statistics;
            resultDiv.innerHTML = `
                <h4>数据统计摘要</h4>
                <table>
                    <tr><th>指标</th><th>值</th></tr>
                    <tr><td>总记录数</td><td>${stats.total_records || '-'}</td></tr>
                    <tr><td>最低温度</td><td>${stats.min_temperature !== null ? stats.min_temperature + '°C' : '-'}</td></tr>
                    <tr><td>最高温度</td><td>${stats.max_temperature !== null ? stats.max_temperature + '°C' : '-'}</td></tr>
                    <tr><td>平均温度</td><td>${stats.avg_temperature !== null ? stats.avg_temperature.toFixed(2) + '°C' : '-'}</td></tr>
                    <tr><td>最低降水量</td><td>${stats.min_precipitation !== null ? stats.min_precipitation + 'mm' : '-'}</td></tr>
                    <tr><td>最高降水量</td><td>${stats.max_precipitation !== null ? stats.max_precipitation + 'mm' : '-'}</td></tr>
                    <tr><td>平均降水量</td><td>${stats.avg_precipitation !== null ? stats.avg_precipitation.toFixed(2) + 'mm' : '-'}</td></tr>
                </table>
            `;
        } else {
            resultDiv.innerHTML = '<p>没有统计数据</p>';
        }
    } catch (error) {
        resultDiv.innerHTML = `<p class="error">❌ 加载失败: ${error.message}</p>`;
    }
}

let temperatureChart = null;
let precipitationChart = null;
let monthlyChart = null;
let comparisonChart = null;
let predictionChart = null;

async function showTemperatureChart() {
    const tableName = document.getElementById('temp-table').value;
    const city = document.getElementById('temp-city').value;
    const startDate = document.getElementById('temp-start').value;
    const endDate = document.getElementById('temp-end').value;
    
    let url = `/visualization/temperature/trend?table_name=${tableName}`;
    if (city) url += `&city=${encodeURIComponent(city)}`;
    if (startDate) url += `&start_date=${startDate}`;
    if (endDate) url += `&end_date=${endDate}`;
    
    try {
        const response = await fetch(url);
        const data = await response.json();
        
        if (data.success && data.chart_data) {
            const ctx = document.getElementById('temperature-chart').getContext('2d');
            
            if (temperatureChart) {
                temperatureChart.destroy();
            }
            
            temperatureChart = new Chart(ctx, {
                type: 'line',
                data: data.chart_data,
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        title: {
                            display: true,
                            text: '温度趋势图'
                        }
                    },
                    scales: {
                        y: {
                            title: {
                                display: true,
                                text: '温度 (°C)'
                            }
                        }
                    }
                }
            });
        }
    } catch (error) {
        console.error('Error:', error);
    }
}

async function showPrecipitationChart() {
    const tableName = document.getElementById('precip-table').value;
    const city = document.getElementById('precip-city').value;
    const startDate = document.getElementById('precip-start').value;
    const endDate = document.getElementById('precip-end').value;
    
    let url = `/visualization/precipitation/trend?table_name=${tableName}`;
    if (city) url += `&city=${encodeURIComponent(city)}`;
    if (startDate) url += `&start_date=${startDate}`;
    if (endDate) url += `&end_date=${endDate}`;
    
    try {
        const response = await fetch(url);
        const data = await response.json();
        
        if (data.success && data.chart_data) {
            const ctx = document.getElementById('precipitation-chart').getContext('2d');
            
            if (precipitationChart) {
                precipitationChart.destroy();
            }
            
            precipitationChart = new Chart(ctx, {
                type: 'bar',
                data: data.chart_data,
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        title: {
                            display: true,
                            text: '降水量趋势图'
                        }
                    },
                    scales: {
                        y: {
                            title: {
                                display: true,
                                text: '降水量 (mm)'
                            }
                        }
                    }
                }
            });
        }
    } catch (error) {
        console.error('Error:', error);
    }
}

async function showMonthlyChart() {
    const tableName = document.getElementById('monthly-table').value;
    const year = document.getElementById('monthly-year').value;
    
    let url = `/visualization/monthly/avg?table_name=${tableName}`;
    if (year) url += `&year=${year}`;
    
    try {
        const response = await fetch(url);
        const data = await response.json();
        
        if (data.success && data.chart_data) {
            const ctx = document.getElementById('monthly-chart').getContext('2d');
            
            if (monthlyChart) {
                monthlyChart.destroy();
            }
            
            monthlyChart = new Chart(ctx, {
                type: 'line',
                data: data.chart_data,
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        title: {
                            display: true,
                            text: `${year}年月度平均数据`
                        }
                    },
                    scales: {
                        y: {
                            type: 'linear',
                            display: true,
                            position: 'left',
                            title: {
                                display: true,
                                text: '温度 (°C)'
                            }
                        },
                        y1: {
                            type: 'linear',
                            display: true,
                            position: 'right',
                            title: {
                                display: true,
                                text: '降水量 (mm)'
                            },
                            grid: {
                                drawOnChartArea: false
                            }
                        },
                        y2: {
                            type: 'linear',
                            display: true,
                            position: 'right',
                            title: {
                                display: true,
                                text: '湿度 (%)'
                            },
                            grid: {
                                drawOnChartArea: false
                            }
                        }
                    }
                }
            });
        }
    } catch (error) {
        console.error('Error:', error);
    }
}

async function showComparisonChart() {
    const tableName = document.getElementById('compare-table').value;
    const cities = document.getElementById('compare-cities').value.split(',').map(c => c.trim()).filter(c => c);
    const metric = document.getElementById('compare-metric').value;
    
    if (cities.length === 0) {
        alert('请输入至少一个城市');
        return;
    }
    
    let url = `/visualization/city/comparison?table_name=${tableName}&metric=${metric}`;
    cities.forEach(city => {
        url += `&cities=${encodeURIComponent(city)}`;
    });
    
    try {
        const response = await fetch(url);
        const data = await response.json();
        
        if (data.success && data.chart_data) {
            const ctx = document.getElementById('comparison-chart').getContext('2d');
            
            if (comparisonChart) {
                comparisonChart.destroy();
            }
            
            comparisonChart = new Chart(ctx, {
                type: 'line',
                data: data.chart_data,
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        title: {
                            display: true,
                            text: `城市对比分析 - ${data.chart_data.metric_label || metric}`
                        }
                    }
                }
            });
        }
    } catch (error) {
        console.error('Error:', error);
    }
}

async function trainModel() {
    const tableName = document.getElementById('train-table').value;
    const city = document.getElementById('train-city').value;
    const target = document.getElementById('train-target').value;
    const modelType = document.getElementById('train-model').value;
    
    const resultDiv = document.getElementById('train-result');
    
    if (!city) {
        alert('请输入城市名称');
        return;
    }
    
    resultDiv.innerHTML = '<p>正在训练模型，请稍候...</p>';
    
    try {
        const response = await fetch('/prediction/train', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                table_name: tableName,
                city: city,
                target: target,
                model_type: modelType
            })
        });
        
        const data = await response.json();
        
        if (data.success) {
            resultDiv.innerHTML = `
                <p class="success">✅ 模型训练成功！</p>
                <p>城市: ${data.city}</p>
                <p>目标变量: ${data.target}</p>
                <p>模型类型: ${data.model_type}</p>
                <p>模型路径: ${data.model_path}</p>
            `;
            loadModels();
        } else {
            resultDiv.innerHTML = `<p class="error">❌ 训练失败: ${data.error}</p>`;
        }
    } catch (error) {
        resultDiv.innerHTML = `<p class="error">❌ 请求失败: ${error.message}</p>`;
    }
}

async function loadModels() {
    const resultDiv = document.getElementById('models-list');
    resultDiv.innerHTML = '<p>正在加载模型列表...</p>';
    
    try {
        const response = await fetch('/prediction/models');
        const data = await response.json();
        
        if (data.success && data.models.length > 0) {
            resultDiv.innerHTML = `
                <p>找到 ${data.models.length} 个模型:</p>
                <table>
                    <tr><th>城市</th><th>目标变量</th><th>文件名</th></tr>
                    ${data.models.map(m => `
                        <tr>
                            <td>${m.city}</td>
                            <td>${m.target}</td>
                            <td>${m.filename}</td>
                        </tr>
                    `).join('')}
                </table>
            `;
        } else {
            resultDiv.innerHTML = '<p>没有找到可用模型，请先训练模型</p>';
        }
    } catch (error) {
        resultDiv.innerHTML = `<p class="error">❌ 加载失败: ${error.message}</p>`;
    }
}

async function makePrediction() {
    const city = document.getElementById('predict-city').value;
    const target = document.getElementById('predict-target').value;
    const days = document.getElementById('predict-days').value;
    
    const resultDiv = document.getElementById('predict-result');
    
    if (!city) {
        alert('请输入城市名称');
        return;
    }
    
    resultDiv.innerHTML = '<p>正在进行预测，请稍候...</p>';
    
    try {
        const response = await fetch('/prediction/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                city: city,
                target: target,
                days: parseInt(days)
            })
        });
        
        const data = await response.json();
        
        if (data.success) {
            resultDiv.innerHTML = `
                <p class="success">✅ 预测成功！</p>
                <p>预测ID: ${data.prediction_id}</p>
                <p>城市: ${data.city}</p>
                <p>目标变量: ${data.target}</p>
                <p>预测天数: ${data.days}</p>
                <h4>预测结果:</h4>
                <table>
                    <tr><th>日期</th><th>预测值</th></tr>
                    ${data.predictions.map(p => `
                        <tr>
                            <td>${p.date}</td>
                            <td>${p.prediction !== null ? p.prediction : '-'}</td>
                        </tr>
                    `).join('')}
                </table>
            `;
            
            drawPredictionChart(data.predictions, target);
        } else {
            resultDiv.innerHTML = `<p class="error">❌ 预测失败: ${data.error}</p>`;
        }
    } catch (error) {
        resultDiv.innerHTML = `<p class="error">❌ 请求失败: ${error.message}</p>`;
    }
}

function drawPredictionChart(predictions, target) {
    const ctx = document.getElementById('prediction-chart').getContext('2d');
    
    if (predictionChart) {
        predictionChart.destroy();
    }
    
    const labels = predictions.map(p => p.date);
    const values = predictions.map(p => p.prediction);
    
    predictionChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: `预测${target === 'temperature' ? '温度 (°C)' : '降水量 (mm)'}`,
                data: values,
                borderColor: 'rgb(255, 99, 132)',
                backgroundColor: 'rgba(255, 99, 132, 0.1)',
                fill: true,
                tension: 0.4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                title: {
                    display: true,
                    text: `${labels[0]} - ${labels[labels.length - 1]} 预测趋势`
                }
            }
        }
    });
}

async function loadPredictionHistory() {
    const city = document.getElementById('history-city').value;
    const limit = document.getElementById('history-limit').value;
    const resultDiv = document.getElementById('history-result');
    
    let url = `/prediction/history?limit=${limit}`;
    if (city) url += `&city=${encodeURIComponent(city)}`;
    
    resultDiv.innerHTML = '<p>正在加载历史记录...</p>';
    
    try {
        const response = await fetch(url);
        const data = await response.json();
        
        if (data.success && data.history.length > 0) {
            resultDiv.innerHTML = `
                <table>
                    <tr><th>ID</th><th>城市</th><th>目标</th><th>预测日期</th><th>天数</th><th>模型类型</th><th>创建时间</th></tr>
                    ${data.history.map(h => `
                        <tr>
                            <td>${h.id}</td>
                            <td>${h.city}</td>
                            <td>${h.target}</td>
                            <td>${h.prediction_date}</td>
                            <td>${h.days}</td>
                            <td>${h.model_type || '-'}</td>
                            <td>${h.created_at}</td>
                        </tr>
                    `).join('')}
                </table>
            `;
        } else {
            resultDiv.innerHTML = '<p>没有预测历史记录</p>';
        }
    } catch (error) {
        resultDiv.innerHTML = `<p class="error">❌ 加载失败: ${error.message}</p>`;
    }
}

async function evaluatePrediction() {
    const predictionId = document.getElementById('eval-prediction-id').value;
    const resultDiv = document.getElementById('eval-result');
    
    if (!predictionId) {
        alert('请输入预测ID');
        return;
    }
    
    resultDiv.innerHTML = '<p>正在评估预测结果...</p>';
    
    try {
        const response = await fetch(`/evaluation/metrics/${predictionId}`);
        const data = await response.json();
        
        if (data.success) {
            const metrics = data.metrics;
            resultDiv.innerHTML = `
                <p class="success">✅ 评估完成！</p>
                <h4>评估指标:</h4>
                <table>
                    <tr><th>指标</th><th>值</th></tr>
                    <tr><td>MAE (平均绝对误差)</td><td>${metrics.mae !== null ? metrics.mae : '-'}</td></tr>
                    <tr><td>MSE (均方误差)</td><td>${metrics.mse !== null ? metrics.mse : '-'}</td></tr>
                    <tr><td>RMSE (均方根误差)</td><td>${metrics.rmse !== null ? metrics.rmse : '-'}</td></tr>
                    <tr><td>R² (决定系数)</td><td>${metrics.r2 !== null ? metrics.r2 : '-'}</td></tr>
                    <tr><td>MAPE (平均绝对百分比误差)</td><td>${metrics.mape !== null ? metrics.mape + '%' : '-'}</td></tr>
                </table>
            `;
        } else {
            resultDiv.innerHTML = `<p class="error">❌ 评估失败: ${data.error}</p>`;
        }
    } catch (error) {
        resultDiv.innerHTML = `<p class="error">❌ 请求失败: ${error.message}</p>`;
    }
}

async function showEvaluationTrend() {
    const city = document.getElementById('trend-city').value;
    const target = document.getElementById('trend-target').value;
    const limit = document.getElementById('trend-limit').value;
    const resultDiv = document.getElementById('trend-result');
    
    if (!city) {
        alert('请输入城市名称');
        return;
    }
    
    resultDiv.innerHTML = '<p>正在加载评估趋势...</p>';
    
    try {
        const response = await fetch(`/evaluation/trend/${encodeURIComponent(city)}?target=${target}&limit=${limit}`);
        const data = await response.json();
        
        if (data.success && data.evaluations.length > 0) {
            resultDiv.innerHTML = `
                <table>
                    <tr><th>评估时间</th><th>MAE</th><th>RMSE</th><th>R²</th><th>MAPE</th></tr>
                    ${data.evaluations.map(e => `
                        <tr>
                            <td>${e.evaluated_at}</td>
                            <td>${e.mae !== null ? e.mae : '-'}</td>
                            <td>${e.rmse !== null ? e.rmse : '-'}</td>
                            <td>${e.r2_score !== null ? e.r2_score : '-'}</td>
                            <td>${e.mape !== null ? e.mape + '%' : '-'}</td>
                        </tr>
                    `).join('')}
                </table>
            `;
        } else {
            resultDiv.innerHTML = '<p>没有评估趋势数据</p>';
        }
    } catch (error) {
        resultDiv.innerHTML = `<p class="error">❌ 加载失败: ${error.message}</p>`;
    }
}

async function showEvaluationSummary() {
    const city = document.getElementById('summary-city').value;
    const target = document.getElementById('summary-target').value;
    const resultDiv = document.getElementById('summary-result');
    
    let url = '/evaluation/summary?';
    if (city) url += `city=${encodeURIComponent(city)}&`;
    if (target) url += `target=${target}`;
    
    resultDiv.innerHTML = '<p>正在加载评估摘要...</p>';
    
    try {
        const response = await fetch(url);
        const data = await response.json();
        
        if (data.success && data.summary) {
            const summary = data.summary;
            resultDiv.innerHTML = `
                <h4>评估摘要统计:</h4>
                <table>
                    <tr><th>指标</th><th>值</th></tr>
                    <tr><td>总评估次数</td><td>${summary.total_evaluations || 0}</td></tr>
                    <tr><td>平均 MAE</td><td>${summary.avg_mae !== null ? summary.avg_mae : '-'}</td></tr>
                    <tr><td>平均 MSE</td><td>${summary.avg_mse !== null ? summary.avg_mse : '-'}</td></tr>
                    <tr><td>平均 RMSE</td><td>${summary.avg_rmse !== null ? summary.avg_rmse : '-'}</td></tr>
                    <tr><td>平均 R²</td><td>${summary.avg_r2 !== null ? summary.avg_r2 : '-'}</td></tr>
                    <tr><td>最小 RMSE</td><td>${summary.min_rmse !== null ? summary.min_rmse : '-'}</td></tr>
                    <tr><td>最大 RMSE</td><td>${summary.max_rmse !== null ? summary.max_rmse : '-'}</td></tr>
                </table>
            `;
        } else {
            resultDiv.innerHTML = '<p>没有评估摘要数据</p>';
        }
    } catch (error) {
        resultDiv.innerHTML = `<p class="error">❌ 加载失败: ${error.message}</p>`;
    }
}
