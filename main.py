from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from stock_lib import get_stock_data, StockPredictor, get_market_sentiment
import numpy as np
from typing import List, Dict, Any

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {
        "status": "API Aktif",
        "message": "Selamat datang di API Prediksi Saham HMM. Buka /docs untuk mencoba prediksi."
    }

class StockRequest(BaseModel):
    ticker: str
    timeframe: str = "daily"

class StockHistoryItem(BaseModel):
    date: str
    price: float
    state: int
    state_desc: str

class ForecastModel(BaseModel):
    next_day_price: float
    direction: str
    confidence: str

class RiskMetrics(BaseModel):
    var_95: float
    var_99: float
    risk_level: str

class SentimentModel(BaseModel):
    score: float
    status: str
    news_headlines: List[str]

class ForecastCone(BaseModel):
    upper_bound: List[float]
    lower_bound: List[float]
    mean_path: List[float]

class StockResponse(BaseModel):
    ticker: str
    timeframe: str
    last_price: float
    state: int
    description: str
    state_desc: str
    forecast: ForecastModel
    risk_metrics: RiskMetrics
    sentiment_analysis: SentimentModel
    rsi: float
    market_entropy: float
    forecast_cone: ForecastCone
    history: List[StockHistoryItem]

@app.post("/predict", response_model=StockResponse)
async def predict_stock_state(request: StockRequest):
    ticker = request.ticker
    timeframe = request.timeframe
    try:
        # 1. Fetch Data with Timeframe
        df = get_stock_data(ticker, timeframe=timeframe)
        last_price = float(df['Close'].iloc[-1])
        
        # 2. Train Model On-the-fly
        # Adjust n_bins if data is sparse (e.g. yearly) to avoid errors, 
        # but for simplicity we keep it standard.
        predictor = StockPredictor(n_states=3, n_bins=5)
        returns, discrete_seq, rsi_series = predictor.preprocess(df)
        last_rsi = float(rsi_series.iloc[-1])
        
        # Train
        predictor.train(discrete_seq, returns=returns)
        
        # 3. Predict State
        # Get path for the entire sequence
        states = predictor.predict_states(discrete_seq)
        current_state = int(states[-1])
        
        # 4. Interpret State (Heuristic Mapping)
        # Use index from returns to ensure alignment (handles dropped NaNs from RSI)
        df_aligned = df.loc[returns.index].copy()
        df_aligned['State'] = states
        df_aligned['Return'] = returns
        
        # Calculate meanings for ALL states first
        state_map = {}
        for s in range(predictor.n_states):
             s_ret = df_aligned[df_aligned['State'] == s]['Return'].mean()
             if s_ret > 0.001:
                 state_map[s] = "Bullish"
             elif s_ret < -0.001:
                 state_map[s] = "Bearish"
             else:
                 state_map[s] = "Neutral"

        avg_return = df_aligned[df_aligned['State'] == current_state]['Return'].mean()
        
        if avg_return > 0.001:
            desc = "Bullish"
        elif avg_return < -0.001:
            desc = "Bearish"
        else:
            desc = "Neutral/Volatile"

        # 5. Forecast Next Day
        forecast_data = predictor.predict_next_day(last_price, current_state)

        # 6. Quant Features: Entropy & GBM
        entropy = predictor.get_market_entropy(discrete_seq)
        cone_data = predictor.simulate_future_paths(last_price, current_state)
        risk_data = predictor.get_risk_metrics(current_state)

        # 7. Sentiment Analysis
        sentiment_data = get_market_sentiment(ticker)

        # 8. Prepare History (Last 30 days)
        history = []
        # Ensure we don't take more than available
        days_to_take = min(30, len(df_aligned))
        subset = df_aligned.iloc[-days_to_take:]
        
        for date, row in subset.iterrows():
            st = int(row['State'])
            history.append(StockHistoryItem(
                date=date.strftime('%Y-%m-%d'),
                price=float(row['Close']),
                state=st,
                state_desc=state_map.get(st, "Neutral")
            ))

        return StockResponse(
            ticker=ticker,
            timeframe=timeframe,
            last_price=last_price,
            state=current_state,
            description=desc,
            state_desc=desc,
            forecast=ForecastModel(**forecast_data),
            risk_metrics=RiskMetrics(**risk_data),
            sentiment_analysis=SentimentModel(**sentiment_data),
            rsi=last_rsi,
            market_entropy=entropy,
            forecast_cone=ForecastCone(**cone_data),
            history=history
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
