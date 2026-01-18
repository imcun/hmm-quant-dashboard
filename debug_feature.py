from stock_lib import get_stock_data, StockPredictor
import pandas as pd
import traceback

def debug():
    try:
        print("1. Fetching Data...")
        df = get_stock_data("BBCA.JK", timeframe="daily")
        
        print("2. Preprocessing...")
        predictor = StockPredictor(n_states=3, n_bins=5)
        returns, discrete_seq = predictor.preprocess(df)
        print(f"Returns shape: {returns.shape}")
        print(f"Discrete seq shape: {discrete_seq.shape}")
        
        print("3. Training...")
        predictor.train(discrete_seq)
        
        print("4. Predicting States...")
        states = predictor.predict_states(discrete_seq)
        print(f"States shape: {states.shape}")
        
        print("5. Calc Means...")
        # Check alignment
        print(f"Returns type: {type(returns)}")
        print(f"States type: {type(states)}")
        
        predictor.calculate_state_means(returns, states)
        print("Means:", predictor.state_means)
        
        print("6. Forecast...")
        last_price = float(df['Close'].iloc[-1])
        current_state = int(states[-1])
        fc = predictor.predict_next_day(last_price, current_state)
        print("Forecast:", fc)
        
    except Exception:
        traceback.print_exc()

if __name__ == "__main__":
    debug()
