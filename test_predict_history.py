import requests
import time

def test_predict_history():
    url = "http://127.0.0.1:8000/predict"
    payload = {"ticker": "BBCA.JK"}
    
    print(f"Testing {url}...")
    try:
        # Retry loop for server wake up
        for i in range(10):
            try:
                response = requests.post(url, json=payload)
                if response.status_code == 200:
                    data = response.json()
                    print("Success!")
                    print(f"Ticker: {data['ticker']}")
                    print(f"Current State: {data['state']} ({data['description']})")
                    
                    if 'history' in data:
                        print(f"History items: {len(data['history'])}")
                        if len(data['history']) > 0:
                            print("Last history item:", data['history'][-1])
                    else:
                        print("History field missing!")
                    return
            except requests.ConnectionError:
                pass
            
            time.sleep(1)
            print(f"Waiting for server... ({i+1})")
        print("Server unresponsive.")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_predict_history()
