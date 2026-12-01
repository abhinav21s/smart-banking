"""
Convenience script: generates 15,000 transactions via the Data API bulk endpoint.
Run after starting the data_api service.

Usage:
    python generate_data.py
    python generate_data.py --count 10000
"""
import sys
import requests

DATA_API_URL = "http://localhost:8001"

count = 15000
if "--count" in sys.argv:
    idx = sys.argv.index("--count")
    count = int(sys.argv[idx + 1])

print(f"Generating {count} transactions via {DATA_API_URL} ...")
resp = requests.post(f"{DATA_API_URL}/api/transactions/generate/bulk?count={count}", timeout=120)
resp.raise_for_status()
data = resp.json()
print(data.get("message", data))
