import requests
import time

def test_forecast():
    url = "http://127.0.0.1:8000/predict"
    payload = {"ticker": "BBCA.JK"}
    
    print(f"Testing {url} for Forecast...")
    try:
        # Retry loop for server wake up
        for i in range(10):
            try:
                response = requests.post(url, json=payload)
                if response.status_code == 200:
                    data = response.json()
                    print("Success!")
                    
                    if 'forecast' in data:
                        fc = data['forecast']
                        print("Forecast Data:")
                        print(f"  Next Day Price: {fc['next_day_price']}")
                        print(f"  Direction: {fc['direction']}")
                        print(f"  Confidence: {fc['confidence']}")
                    else:
                        print("Forecast field missing!")
                    return
            except requests.ConnectionError:
                pass
            
            time.sleep(1)
            print(f"Waiting for server... ({i+1})")
        print("Server unresponsive.")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_forecast()
