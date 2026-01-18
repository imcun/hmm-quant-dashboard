
import requests
import json

def test_api():
    url = "http://127.0.0.1:8000/predict"
    payload = {
        "ticker": "BBCA.JK",
        "timeframe": "daily"
    }
    
    try:
        print(f"Testing {url} for Quant Features...")
        response = requests.post(url, json=payload)
        
        if response.status_code == 200:
            data = response.json()
            print("Success!")
            print(f"Ticker: {data['ticker']}")
            print(f"Market Entropy: {data['market_entropy']:.4f}")
            print(f"Upper Bound Len: {len(data['forecast_cone']['upper_bound'])}")
            print(f"Mean Path Len: {len(data['forecast_cone']['mean_path'])}")
            print(f"Lower Bound Len: {len(data['forecast_cone']['lower_bound'])}")
            print("Cone Example (First 3):", data['forecast_cone']['mean_path'][:3])
            
        else:
            print(f"Failed: {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_api()
