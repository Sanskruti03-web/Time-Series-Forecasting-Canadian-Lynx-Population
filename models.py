import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

def train_holt_winters(data, seasonal_periods=10):
    """
    Trains an additive Holt-Winters model.
    Lynx data usually has a ~10 year cycle.
    """
    # trend='add', seasonal='add', damped=True often works well for nature cycles
    model = ExponentialSmoothing(
        data, 
        trend='add', 
        seasonal='add', 
        seasonal_periods=seasonal_periods
    ).fit()
    return model

def prepare_mlp_data(data, lag_features=5):
    """
    Converts time series to X, y for supervised learning.
    X = [t-lag, ..., t-1], y = t
    """
    df = pd.DataFrame(data)
    cols = []
    for i in range(lag_features, 0, -1):
        cols.append(df.shift(i))
    cols.append(df)
    
    agg = pd.concat(cols, axis=1)
    agg.dropna(inplace=True)
    
    X = agg.iloc[:, :-1].values
    y = agg.iloc[:, -1].values
    return X, y

def train_mlp(data, lag_features=5):
    """
    Trains an MLP Regressor.
    Returns the model and the scaler.
    """
    X, y = prepare_mlp_data(data, lag_features)
    
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()
    
    model = MLPRegressor(
        hidden_layer_sizes=(50, 50), 
        max_iter=2000, 
        random_state=42, 
        learning_rate_init=0.01
    )
    model.fit(X_scaled, y_scaled)
    
    return model, scaler_X, scaler_y, lag_features

def forecast_mlp(model, scaler_X, scaler_y, last_window, steps=10):
    """
    Recursive forecasting with MLP.
    """
    forecast = []
    current_window = last_window.reshape(1, -1) # Shape (1, lag)
    
    for _ in range(steps):
        # Scale input
        curr_scaled = scaler_X.transform(current_window)
        
        # Predict
        pred_scaled = model.predict(curr_scaled)
        pred = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).item()
        
        forecast.append(pred)
        
        # Update window: shift left, add new prediction
        # current_window is (1, lag)
        new_window = np.roll(current_window, -1)
        new_window[0, -1] = pred
        current_window = new_window
        
    return forecast
