import pandas as pd
import matplotlib.pyplot as plt
from stock_lib import get_stock_data, StockPredictor

def main():
    ticker = 'BBCA.JK'
    
    # 1. Get Data
    try:
        df = get_stock_data(ticker)
    except Exception as e:
        print(f"Error fetching data: {e}")
        return

    # 2. Prepare Model
    predictor = StockPredictor(n_states=3, n_bins=5)
    
    # 3. Preprocess
    returns, discrete_seq = predictor.preprocess(df)
    
    # Align df with returns (first row is NaN in pct_change)
    df_aligned = df.iloc[1:].copy()
    
    # 4. Train
    predictor.train(discrete_seq)
    
    # 5. Predict States
    states = predictor.predict_states(discrete_seq)
    df_aligned['State'] = states
    
    # 6. Plotting
    print("Generating plot...")
    plt.figure(figsize=(15, 7))
    plt.plot(df_aligned.index, df_aligned['Close'], color='black', linewidth=1, label='Close Price')
    
    # Colors for states
    state_colors = ['green', 'red', 'yellow', 'blue', 'orange'] 
    
    # Helper to find runs
    df_aligned['group'] = (df_aligned['State'] != df_aligned['State'].shift()).cumsum()
    
    for _, group in df_aligned.groupby('group'):
        state = group['State'].iloc[0]
        start_date = group.index[0]
        end_date = group.index[-1]
        
        color = state_colors[state % len(state_colors)]
        plt.axvspan(start_date, end_date, color=color, alpha=0.3, label=f'State {state}')

    # Deduplicate legend
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc='best')
    
    plt.title(f"{ticker} Stock Analysis with HMM (Hidden States)")
    plt.xlabel("Date")
    plt.ylabel("Price IDR")
    plt.grid(True, alpha=0.3)
    
    output_file = "hmm_result.png"
    plt.savefig(output_file)
    print(f"Plot saved to {output_file}")

if __name__ == "__main__":
    main()
