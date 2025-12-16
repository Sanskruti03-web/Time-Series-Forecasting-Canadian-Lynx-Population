# Canadian Lynx Population Forecasting 📉

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Statsmodels-TSA-orange?style=for-the-badge)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

A comparative time-series analysis project predicting the cyclical population of Canadian Lynx. This system benchmarks **Classical Statistical Models (Holt-Winters)** against **Machine Learning (MLP Neural Networks)** to forecast multi-year population trends.

## 📸 Dashboard Demo

![Dashboard Screenshot](assets/dashboard.png)

*The dashboard visualizes the 10-year cyclical nature of the population and overlaps forecasts from both models for comparative analysis.*

## 🚀 Key Features

*   **📈 Holt-Winters Exponential Smoothing**: Implements additive seasonality (period=10) to capture the biological cycles of the Lynx population.
*   **🧠 Multi-Layer Perceptron (MLP)**: Uses a supervised learning approach with lag features (sliding window) to learn temporal patterns.
*   **📊 Interactive Visualization**: A Chart.js powered dashboard allowing deep inspection of historical vs. predicted values.
*   **📉 Error Analysis**: Real-time RMSE calculation to evaluate model performance (In-Sample).

## 🛠️ Tech Stack

*   **Language**: Python 3.12
*   **Data**: Statsmodels (Available Lynx Database)
*   **Modeling**: 
    *   `statsmodels.tsa.holtwinters`
    *   `sklearn.neural_network.MLPRegressor`
*   **Backend**: Flask
*   **Frontend**: HTML5, Chart.js

## 🏁 Getting Started

### Installation

1.  **Navigate to the project directory**:
    ```bash
    cd lynx_forecasting
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

### Usage

1.  **Run the Application**:
    ```bash
    # Run as a module from the root directory
    cd ..
    python -m lynx_forecasting.app
    ```

2.  **View Forecasts**:
    Open your browser to `http://127.0.0.1:3001`.

## 📊 Results Summary

| Model | Technique | Strengths |
| :--- | :--- | :--- |
| **Holt-Winters** | Additive Seasonality | Excellent at capturing the rigid 10-year cycle amplitude. Interpretable components. |
| **MLP (Neural Net)** | Non-linear Regression | Adapts to subtle pattern shifts but requires careful tuning of lag features (`t-5` window used). |

---
*Built for the Time-Series Analysis Portfolio 2025.*
