CREATE DATABASE IF NOT EXISTS weather_prediction 
CHARACTER SET utf8mb4 
COLLATE utf8mb4_unicode_ci;

USE weather_prediction;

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
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS evaluations (
    id VARCHAR(36) PRIMARY KEY,
    prediction_id VARCHAR(36) NOT NULL,
    city VARCHAR(100) NOT NULL,
    `table` VARCHAR(100),
    start_date DATE,
    end_date DATE,
    target_variable VARCHAR(50),
    mae DOUBLE,
    mse DOUBLE,
    rmse DOUBLE,
    r2_score DOUBLE,
    mape DOUBLE,
    evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE CASCADE,
    INDEX idx_prediction_id (prediction_id),
    INDEX idx_city_target (city, target_variable)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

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
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
