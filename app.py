from flask import Flask, render_template, jsonify
from lynx_forecasting.data_loader import load_lynx_data
from lynx_forecasting.models import train_holt_winters, train_mlp, forecast_mlp
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error


app = Flask(__name__)

# Cache models and forecasts
lynx_series = load_lynx_data()
data_values = lynx_series.values

# Train HW
hw_model = train_holt_winters(data_values)
hw_forecast = hw_model.forecast(20) # Forecast 20 years

# Train MLP
mlp_model, scaler_X, scaler_y, lag = train_mlp(data_values)
# For MLP forecasting, we need the last window
last_window = data_values[-lag:]
mlp_forecast_values = forecast_mlp(mlp_model, scaler_X, scaler_y, last_window, steps=20)


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/data')
def get_data():
    # Prepare historical data
    # lynx_series.index is PeriodIndex (Year)
    years = lynx_series.index.year.astype(str).tolist()
    historical = lynx_series.values.tolist()
    
    # Prepare forecast years
    last_year = lynx_series.index[-1].year
    future_years = [str(last_year + i) for i in range(1, 21)]
    
    return jsonify({
        'years': years,
        'values': historical,
        'forecast_years': future_years,
        'hw_forecast': hw_forecast.tolist(),
        'mlp_forecast': mlp_forecast_values
    })

@app.route('/api/metrics')
def get_metrics():
    # Calculate in-sample error (simple check)
    hw_fitted = hw_model.fittedvalues
    hw_rmse = np.sqrt(mean_squared_error(data_values, hw_fitted))
    
    # MLP in-sample requires predicting strictly
    # Skipping detailed MLP in-sample for speed, just returning HW metrics for now
    
    return jsonify({
        'hw_rmse': round(hw_rmse, 2),
        'model_info': {
            'hw': 'Holt-Winters (Additive, Period=10)',
            'mlp': 'MLP Regressor (Hidden=(50,50), Lag=5)'
        }
    })

if __name__ == '__main__':
    app.run(debug=True, port=3001)
