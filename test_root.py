import requests
import time

def test_root():
    url = "http://127.0.0.1:8000/"
    print(f"Testing {url}...")
    try:
        for i in range(10):
            try:
                response = requests.get(url)
                if response.status_code == 200:
                    print("Success!")
                    print(response.json())
                    return
            except requests.ConnectionError:
                pass
            time.sleep(1)
            print(f"Waiting for server... ({i+1})")
        print("Server unresponsive.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_root()
