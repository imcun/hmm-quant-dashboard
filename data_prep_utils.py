import yfinance as yf
import numpy as np
import pandas as pd

def fetch_and_prepare_data(ticker_symbol):
    """
    Fetches stock data and preprocesses it for HMM training.
    
    Args:
        ticker_symbol (str): Ticker symbol (e.g., 'TLKM.JK').
        
    Returns:
        np.array: 2D array of shape (n_samples, n_features) containing
                  Log Returns and Fractional Range.
    """
    print(f"Fetching data for {ticker_symbol}...")
    # Fetch 1 year of data with 1 day interval
    df = yf.download(ticker_symbol, period='1y', interval='1d', progress=False)
    
    if df.empty:
        raise ValueError(f"No data found for {ticker_symbol}")

    # Ensure we use Close, High, Low, Open columns
    # Calculate Log Returns
    # log_ret = ln(Pt / Pt-1)
    df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # Calculate Fractional Range
    # frac_range = (High - Low) / Open
    df['Frac_Range'] = (df['High'] - df['Low']) / df['Open']
    
    # Drop NaN values created by shift() and potential missing data
    df_clean = df.dropna().copy()
    
    # Select features for HMM
    features = df_clean[['Log_Return', 'Frac_Range']].values
    
    return features

if __name__ == "__main__":
    # Example usage for 'TLKM.JK'
    ticker = 'TLKM.JK'
    try:
        data = fetch_and_prepare_data(ticker)
        print(f"\nData prepared for {ticker}.")
        print(f"Shape: {data.shape}")
        print("First 5 rows (Log Return, Frac Range):")
        print(data[:5])
        
        # Verify it's ready for hmmlearn (no NaNs, no Infs)
        if np.any(np.isnan(data)) or np.any(np.isinf(data)):
            print("Warning: Data contains NaNs or Infs!")
        else:
            print("Data is clean and ready for hmmlearn.")
            
    except Exception as e:
        print(f"Error: {e}")
