import requests
import time

def test_timeframe():
    url = "http://127.0.0.1:8000/predict"
    
    timeframes = ['daily', 'weekly', 'monthly', 'quarterly', 'yearly']
    
    print(f"Testing {url} for Timeframes...")
    
    # Wait loop for server
    server_ready = False
    for i in range(10):
        try:
            requests.get("http://127.0.0.1:8000/")
            server_ready = True
            break
        except:
            time.sleep(1)
            print("Waiting for server...")
            
    if not server_ready:
        print("Server failed to start")
        return

    for tf in timeframes:
        print(f"\n--- Testing Timeframe: {tf} ---")
        payload = {"ticker": "BBCA.JK", "timeframe": tf}
        try:
            response = requests.post(url, json=payload)
            if response.status_code == 200:
                data = response.json()
                print("Success!")
                print(f"Ticker: {data['ticker']}")
                print(f"Timeframe: {data['timeframe']}")
                print(f"History Items: {len(data['history'])}")
                if len(data['history']) > 0:
                     print(f"Last Date: {data['history'][-1]['date']}")
            else:
                print(f"Failed: {response.status_code}")
                print(response.text)
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    test_timeframe()
