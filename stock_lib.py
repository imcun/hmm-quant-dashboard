import pandas as pd
import yfinance as yf
from hmm import HMM
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Suppress yfinance progress bars and future warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

def get_stock_data(ticker, timeframe="daily"):
    """
    Fetch stock data from Yahoo Finance with specific timeframe.
    Timeframes: daily, weekly, monthly, quarterly, yearly.
    """
    print(f"Fetching data for {ticker} ({timeframe})...")
    
    # Map timeframe to yfinance parameters
    if timeframe == 'daily':
        period = "2y"
        interval = "1d"
    elif timeframe == 'weekly':
        period = "5y"
        interval = "1wk"
    elif timeframe == 'monthly':
        period = "max"
        interval = "1mo"
    elif timeframe == 'quarterly':
        period = "max"
        interval = "1mo" # Fetch monthly then resample
    elif timeframe == 'yearly':
        period = "max"
        interval = "1mo" # Fetch monthly then resample
    else:
        # Default fallback
        period = "2y"
        interval = "1d"

    df = yf.download(ticker, period=period, interval=interval, progress=False, multi_level_index=False)
    
    if df.empty:
        raise ValueError("No data found for ticker.")

    # Resampling for Quarterly and Yearly
    if timeframe == 'quarterly':
        # Resample to Quarter End, taking the last value
        df = df.resample('Q').last().dropna()
    elif timeframe == 'yearly':
        # Resample to Year End
        df = df.resample('Y').last().dropna()
        
    return df

class StockPredictor:
    def __init__(self, n_states=3, n_bins=7):
        self.n_states = n_states
        self.n_bins = n_bins
        self.hmm = HMM(num_states=n_states, num_observations=n_bins, random_seed=42)
        self.scaler = None
        self.kmeans = None
        self.state_means = {}
        self.state_stds = {}

    def calculate_rsi(self, series, period=14):
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    def preprocess(self, df):
        """Calculate features (Returns, Range, RSI) and discretize using KMeans."""
        import numpy as np
        
        # 1. Feature Engineering
        df['Return'] = df['Close'].pct_change()
        df['Range'] = (df['High'] - df['Low']) / df['Open']
        
        # Robust RSI Calculation
        data_len = len(df)
        if data_len < 15:
            # Not enough data for standard RSI-14
            if data_len > 5:
                # Dynamic Window: Use smaller window
                dynamic_period = max(2, data_len - 2)
                df['RSI'] = self.calculate_rsi(df['Close'], period=dynamic_period)
            else:
                # Too little data: Fallback to Neutral RSI
                df['RSI'] = 50.0
        else:
            # Standard RSI-14
            df['RSI'] = self.calculate_rsi(df['Close'], period=14)
        
        # Replace remaining NaNs in RSI (e.g. from the start) with 50.0 to preserve data
        # This is CRITICAL for year/quarterly data where we don't want to drop everything
        df['RSI'] = df['RSI'].fillna(50.0)

        # Select features and drop NaNs (mainly from Return which has 1 NaN at start)
        features = df[['Return', 'Range', 'RSI']].dropna()
        
        # Minimal Validation
        if len(features) < 3:
             raise ValueError("Data historis terlalu sedikit (< 3) bahkan setelah fallback.")

        # Zero Variance Fix: Add small noise to Returns
        features.loc[:, 'Return'] += np.random.normal(0, 1e-6, len(features))
        
        # 2. Scaling
        self.scaler = StandardScaler()
        scaled_features = self.scaler.fit_transform(features)
        
        # 3. Discretization (Vector Quantization)
        # Verify n_clusters isn't > n_samples
        actual_clusters = min(self.n_bins, len(features))
        if actual_clusters < self.n_bins:
             self.kmeans = KMeans(n_clusters=actual_clusters, random_state=42, n_init=10)
        else:
             self.kmeans = KMeans(n_clusters=self.n_bins, random_state=42, n_init=10)
             
        self.discretized = self.kmeans.fit_predict(scaled_features)
        
        return features['Return'], self.discretized, features['RSI']

    def train(self, obs_seq, returns=None):
        print("Training HMM (Multi-Feature)...")
        self.hmm.train(obs_seq.tolist(), max_iter=100, tol=1e-4)
        
        # Calculate State Means immediately if returns are provided
        if returns is not None:
             print("Calculating State Means inside train...")
             states = self.predict_states(obs_seq)
             self.calculate_state_means(returns, states)
             
        print("Training complete.")

    def predict_states(self, obs_seq):
        return self.hmm.predict(obs_seq.tolist())

    def calculate_state_means(self, returns, states):
        """Calculate average return and std deviation for each hidden state."""
        df = pd.DataFrame({'return': returns, 'state': states})
        self.state_means = df.groupby('state')['return'].mean().to_dict()
        self.state_stds = df.groupby('state')['return'].std().to_dict()
        
        # Fill missing states with default values
        global_mean = returns.mean()
        global_std = returns.std()
        
        for i in range(self.n_states):
            if i not in self.state_means:
                self.state_means[i] = 0.0 # Neural assumption
            if i not in self.state_stds or pd.isna(self.state_stds[i]):
                self.state_stds[i] = global_std if not pd.isna(global_std) else 0.01

    def get_market_entropy(self, obs_seq):
        """Calculate Shannon Entropy of the last state distribution."""
        import numpy as np
        probs = self.hmm.predict_proba(obs_seq.tolist())
        # Avoid log(0)
        probs = np.maximum(probs, 1e-10)
        entropy = -np.sum(probs * np.log(probs))
        # Normalize by log(N) to range [0, 1] if desired, but user just asked for entropy.
        # Max entropy for 3 states is log(3) approx 1.09
        return float(entropy)

    def simulate_future_paths(self, last_price, current_state, days=30, n_sims=100):
        """
        Simulate future price paths using Geometric Brownian Motion (GBM).
        dS = S * (mu*dt + sigma*dW)
        """
        import numpy as np
        
        mu = self.state_means.get(current_state, 0.0)
        sigma = self.state_stds.get(current_state, 0.01)
        dt = 1 # daily step
        
        # GBM Simulation
        # S_t = S_0 * exp((mu - 0.5*sigma^2)*t + sigma*W_t)
        
        simulations = np.zeros((n_sims, days))
        
        for i in range(n_sims):
            price = last_price
            for t in range(days):
                drift = (mu - 0.5 * sigma**2) * dt
                diffusion = sigma * np.sqrt(dt) * np.random.normal()
                price = price * np.exp(drift + diffusion)
                simulations[i, t] = price
        
        # Calculate percentiles
        mean_path = np.mean(simulations, axis=0)
        upper_bound = np.percentile(simulations, 95, axis=0)
        lower_bound = np.percentile(simulations, 5, axis=0)
        
        return {
            "mean_path": mean_path.tolist(),
            "upper_bound": upper_bound.tolist(),
            "lower_bound": lower_bound.tolist()
        }

    def predict_next_day(self, last_price, current_state):
        """
        Predict the next day's price and direction.
        """
        import numpy as np
        
        # 1. Get Transition Probabilities for current_state
        # A[current_state] -> [Prob(to_0), Prob(to_1), Prob(to_2)]
        transition_probs = self.hmm.A[current_state]
        
        # 2. Calculate Expected Return
        # E[R] = Sum(P(next=i) * Mean_Return(i))
        expected_return = 0.0
        for next_state in range(self.n_states):
            prob = transition_probs[next_state]
            mean_ret = self.state_means.get(next_state, 0.0)
            expected_return += prob * mean_ret
            
        # 3. Predict Price
        # Formula: Price_curr * exp(expected_return)
        next_price = last_price * np.exp(expected_return)
        
        # 4. Direction & Confidence
        direction = "Naik" if expected_return > 0 else "Turun"
        confidence = np.max(transition_probs)
        
        return {
            "next_day_price": float(next_price),
            "direction": direction,
            "confidence": f"{confidence:.1%}"
        }

    def get_risk_metrics(self, current_state):
        """
        Calculate Parametric Value at Risk (VaR).
        """
        mu = self.state_means.get(current_state, 0.0)
        sigma = self.state_stds.get(current_state, 0.01)

        # Parametric VaR Formulas
        var_95 = mu - (1.65 * sigma)
        var_99 = mu - (2.33 * sigma)

        # Risk Level Logic
        if var_95 < -0.03:
            risk_level = "High"
        elif var_95 <= -0.01:
             risk_level = "Medium" # -0.03 <= VaR_95 <= -0.01
        else:
             risk_level = "Low" # VaR_95 > -0.01

        return {
            "var_95": float(var_95),
            "var_99": float(var_99),
            "risk_level": risk_level
        }

def get_market_sentiment(ticker):
    """
    Fetch news and calculate sentiment polarity using TextBlob.
    """
    from textblob import TextBlob
    
    try:
        logging_ticker = yf.Ticker(ticker)
        news_list = logging_ticker.news
        
        if not news_list:
            return {
                "score": 0.0,
                "status": "Neutral",
                "news_headlines": []
            }
            
        total_polarity = 0.0
        count = 0
        headlines = []
        
        for item in news_list:
            title = item.get('title', '')
            if title:
                blob = TextBlob(title)
                total_polarity += blob.sentiment.polarity
                count += 1
                headlines.append(title)
                
        # Average Polarity
        avg_score = total_polarity / count if count > 0 else 0.0
        
        # Determine Status
        if avg_score > 0.05:
            status = "Positive"
        elif avg_score < -0.05:
            status = "Negative"
        else:
            status = "Neutral"
            
        return {
            "score": float(avg_score),
            "status": status,
            "news_headlines": headlines[:3] # Return top 3
        }
    except Exception as e:
        print(f"Error fetching sentiment: {e}")
        return {
            "score": 0.0,
            "status": "Neutral",
            "news_headlines": []
        }
