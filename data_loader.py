import pandas as pd
import statsmodels.api as sm
import ssl

# Fix for SSL: CERTIFICATE_VERIFY_FAILED on macOS
ssl._create_default_https_context = ssl._create_unverified_context

def load_lynx_data():
    """
    Loads the Canadian Lynx dataset from statsmodels.
    Returns a Series with a PeriodIndex (Yearly).
    """
    # Load dataset
    dataset = sm.datasets.get_rdataset("lynx", "datasets")
    data = dataset.data
    
    # The dataset has 'time' and 'value'. 
    # 'time' is decimal year (e.g., 1821).
    # Convert to index
    data.index = pd.PeriodIndex(data['time'], freq='Y')
    series = data['value']
    series.name = "Lynx Population"
    
    return series

if __name__ == "__main__":
    series = load_lynx_data()
    print(f"Loaded {len(series)} years of data.")
    print(series.head())
