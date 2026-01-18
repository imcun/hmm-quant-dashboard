import requests
import time
import sys

def test_predict():
    url = "http://127.0.0.1:8000/predict"
    payload = {"ticker": "BBCA.JK"}
    
    print(f"Sending POST to {url} with {payload}...")
    try:
        # Retry logic effectively waits for server to start
        for i in range(5):
            try:
                response = requests.post(url, json=payload)
                response.raise_for_status()
                break
            except requests.exceptions.ConnectionError:
                print(f"Connection refused, retrying ({i+1}/5)...")
                time.sleep(2)
        else:
            print("Failed to connect to server.")
            return

        print("\nResponse Status:", response.status_code)
        print("Response Body:")
        print(response.json())
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    test_predict()
